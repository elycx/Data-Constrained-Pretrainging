"""Durable Slurm controller for training waves, recoverable interruptions, and reporting."""
import fcntl
import os
import shlex
import shutil
import subprocess
import time
from collections import Counter
from cim_common import E, ROOT, atomic_json, digest
from cycle_budget_followup import batches_for
from cycle_start_transfer import read_json
from .plan import GATE, OUT, PEAKS, PLAN, VARIANT

STEP = ["srun", "--cpu-bind=none", "bash", "reproduction/slurm/cycle_grid.sh"]
STATE = OUT / "watch_state.json"
STATUS = OUT / "status.json"
GIB = 1024**3
MAX_GPU = 8 if VARIANT == "full" else 9
DISK_HEADROOM = 22*GIB
RETRYABLE = {"PREEMPTED","TIMEOUT","NODE_FAIL","BOOT_FAIL","CANCELLED","REVOKED"}
TRAIN_LIMITS = {
    "full": ("03:15:00", "00:45:00"),
    "compact": ("03:15:00", "00:25:00"),
    "peak_sweep": ("07:15:00", "01:00:00"),
    "c3e18": ("05:30:00", "00:45:00"),
}


def slurm(*args):
    return subprocess.check_output(args,cwd=ROOT,text=True,timeout=60).strip()


def submit(state, mode, args, **extra):
    # Start steps with an explicit binding policy instead of inheriting this controller's CPU mask.
    command = ["sbatch","--parsable","-N1","-n1",f"--export=ALL,CYCLE_GRID_VARIANT={VARIANT}",*args,
               "--wrap="+shlex.join([*STEP,mode])]
    job = int(slurm(*command).split(";")[0])
    state["jobs"].append(dict(mode=mode,id=job,command=shlex.join(command),submitted_at=time.time(),**extra))
    atomic_json(STATE,state)
    print("SUBMITTED",mode,job,extra,flush=True)
    return job


def accounting(state):
    current = {job:status for job,status in (line.split("|") for line in
               slurm("squeue","-r","-h","-u",os.environ["USER"],"-o","%i|%T").splitlines())}
    active_states = {"PENDING","CONFIGURING","RUNNING","COMPLETING","SUSPENDED","RESIZING","REQUEUED"}
    latest = {i:job for job in state["jobs"] if job["mode"]=="group" for i in job["indices"]}
    gates = [job for job in state["jobs"] if job["mode"]=="gate"]
    targets = {f'{job["id"]}_{i}':job for i,job in latest.items()}
    targets[str(gates[-1]["id"])] = gates[-1]
    terminal = state.setdefault("observed_terminal",{})
    changed = False
    # The accounting daemon is available from the login host. Compute-node jobs
    # use the controller's own user-job records and retain terminal observations.
    for key, job in targets.items():
        if key in current or key in terminal:
            continue
        query = subprocess.run(["scontrol","show","job",key,"-o"],cwd=ROOT,text=True,
                               capture_output=True,timeout=30)
        if query.returncode == 0:
            info = dict(part.split("=",1) for part in query.stdout.split() if "=" in part)
            status = info.get("JobState","")
            if status in active_states:
                current[key] = status
            elif status:
                terminal[key] = [status,info.get("ExitCode","unknown")]
                changed = True
        elif "Invalid job id" in query.stderr and time.time()-job.get("submitted_at",0)>180:
            terminal[key] = ["PURGED","unknown"]
            changed = True
    if changed:
        atomic_json(STATE,state)
    return current,terminal


def progress(group):
    folder = OUT/group["name"]
    if (folder/"complete.json").exists():
        return dict(stage="complete",scored=len(PEAKS))
    scored = sum((folder/f"peak_{p}"/"scores.json").exists() for p in PEAKS)
    prefix = folder/"prefix"/"work"/"restart.json"
    try:
        update = read_json(prefix)["update"]
    except FileNotFoundError:
        update = 0
    current = dict(stage="prefix",scored=scored,update=update)
    for peak in PEAKS:
        branch = folder/f"peak_{peak}"
        meta = branch/"progress.json"
        if meta.exists() and not (branch/"scores.json").exists():
            current = dict(stage="score" if (branch/"complete.json").exists() else "cycle",
                           peak=peak,scored=scored,**read_json(meta))
            break
    return current


def used_scratch(groups):
    result = 0
    for group in groups:
        folder = OUT/group["name"]
        for branch in [folder/"prefix",*(folder/f"peak_{p}" for p in PEAKS)]:
            for path in [*(branch/"work").glob("restart_*.pt"),*branch.glob("*.f32.zst")]:
                try:
                    result += path.stat().st_size
                except FileNotFoundError:
                    pass
    return result


def estimate(group, gate):
    device = gate["depths"][str(group["depth"])]
    start,q = group["prefix_rows"],group["budgets"][-1]["rows"]
    batches = batches_for(start,[*range(start+E,q,E),q])
    first = next(i for i,(_,b) in enumerate(batches,1) if b==start)
    cycles = group["budgets"][-1]["cycles"]
    new_peaks = len(PEAKS)-len(group.get("reused_peaks", {}))
    seconds = ((0 if group.get("reuse_prefix") else first) + new_peaks*(len(batches)-first))*device["step_seconds"]
    seconds += new_peaks*cycles*device["eval_seconds"]
    # Allow time for calibration, weight fitting, validation mixtures, and restart I/O.
    seconds += new_peaks*len(group["budgets"])*240
    pack = min(device["raw_bytes"],int(device["packed_bytes"]*1.22))
    storage = cycles*pack + device["checkpoint_bytes"]*3 + GIB
    return seconds,storage


def launch_gate(state):
    return submit(state,"gate",["-p","gpu","--qos=normal","-c8","--mem=48G","--gres=gpu:h100:1",
        "-t","00:35:00","--time-min=00:16:00","-o","slurm-%j.out","-J","cycle-grid-gate"])


def supervise(state, groups, plan):
    owner = int(os.environ["SLURM_JOB_ID"])
    if not any(job.get("previous")==owner for job in state["jobs"]):
        submit(state,"watch",["-p","dev","--qos=dev","-c2","--mem=8G","-t","08:00:00",
            "-o","slurm-%j.out","-J","cycle-grid-control",f"--dependency=afterany:{owner}"],previous=owner)
    while True:
        try:
            current, accounting_rows = accounting(state)
            if not GATE.exists():
                gates = [job for job in state["jobs"] if job["mode"]=="gate"]
                job = str(gates[-1]["id"])
                atomic_json(STATUS,dict(stage="gpu_gate",jobs=current.get(job),gate_job=int(job)))
                if job not in current and job in accounting_rows:
                    if len(gates) >= 3:
                        atomic_json(STATUS,dict(stage="blocked",reason="GPU gate failed three times",jobs=gates))
                        return
                    launch_gate(state)
                time.sleep(60)
                continue
            gate = read_json(GATE)
            assert gate["plan_sha256"] == digest(PLAN)
            if "estimated_gpu_hours" not in state:
                state["estimated_gpu_hours"] = sum(estimate(g,gate)[0] for g in groups)/3600
                state["reserve_bytes"] = {g["name"]:estimate(g,gate)[1] for g in groups}
                atomic_json(STATE,state)
                print("ESTIMATE_GPU_HOURS",state["estimated_gpu_hours"],flush=True)
            jobs = [j for j in state["jobs"] if j["mode"]=="group"]
            latest = {i:j for j in jobs for i in j["indices"]}
            results = {g["name"]:progress(g) for g in groups}
            completed, active, pending, blocked = [], {}, [], {}
            for i,group in enumerate(groups):
                record = results[group["name"]]
                if record["stage"] == "complete":
                    completed.append(i)
                    continue
                if i not in latest:
                    pending.append(i)
                    continue
                job = latest[i]
                key = f'{job["id"]}_{i}'
                terminal = accounting_rows.get(key)
                if key in current or not terminal:
                    active[i] = current.get(key,"ACCOUNTING")
                    continue
                previous_attempts = [j for j in jobs if i in j["indices"] and j["at_submit"][str(i)]==record]
                failed = terminal[0] not in RETRYABLE and terminal[1] not in {"75:0","0:9"}
                if failed and len(previous_attempts)>=3:
                    blocked[i] = dict(job=key,state=terminal,progress=record)
                else:
                    pending.append(i)
            if len(completed) == len(groups):
                atomic_json(STATUS,dict(stage="report",completed=completed))
                subprocess.run(["python","-m","cycle_grid.report"],cwd=ROOT,check=True)
                atomic_json(STATUS,dict(stage="complete",completed=completed))
                return
            if not active and not pending:
                atomic_json(STATUS,dict(stage="blocked",completed=completed,failures=blocked,groups=results))
                return

            reserve = state["reserve_bytes"]
            held = set(active)|{i for i in pending if i in latest}
            available = shutil.disk_usage(OUT).free + used_scratch(groups) - DISK_HEADROOM
            reservation_bytes = sum(reserve[groups[i]["name"]] for i in held)
            launch = []
            for i in sorted(pending,key=lambda j:(j not in held,j)):
                if len(active)+len(launch)>=MAX_GPU:
                    break
                required = reserve[groups[i]["name"]] if i not in held else 0
                if required and reservation_bytes+required > available:
                    continue
                launch.append(i)
                reservation_bytes += required
            if launch:
                time_limit, time_min = TRAIN_LIMITS[VARIANT]
                submit(state,"group",["-p","gpu","--qos=normal","-c8","--mem=64G","--gres=gpu:h100:1",
                    "-t",time_limit,f"--time-min={time_min}","--signal=TERM@180","-o","slurm-%A_%a.out",
                    "-J","cycle-grid-train","--array="+",".join(map(str,launch))],indices=launch,
                    at_submit={str(i):results[groups[i]["name"]] for i in launch})
            atomic_json(STATUS,dict(stage="training",completed=completed,active=active,queued=launch,
                remaining=pending,failures=blocked,groups=results,estimated_gpu_hours=state["estimated_gpu_hours"],
                scratch_reserved_bytes=reservation_bytes,free_bytes=shutil.disk_usage(OUT).free))
            print("STATUS",len(completed),Counter(active.values()),"remaining",len(pending),"blocked",len(blocked),flush=True)
            time.sleep(120)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
            print("RETRY_CONTROL",type(exc).__name__,flush=True)
            time.sleep(120)


def main():
    with (OUT/"watch.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/"paused.json").exists():
            print("PAUSED",OUT,flush=True)
            return
        if STATUS.exists() and read_json(STATUS)["stage"] in {"complete","blocked"}:
            return
        launch = read_json(OUT/"launch.json")
        assert digest(PLAN) == launch["plan_sha256"]
        plan = read_json(PLAN)
        if STATE.exists():
            state = read_json(STATE)
        else:
            state = dict(jobs=[dict(mode="gate",id=launch["gate_job"],command=launch["gate_command"])])
        supervise(state,plan["groups"],plan)


if __name__ == "__main__":
    main()
