"""Monitor only the six selected 1e18 configurations and collect calibrated scores."""
import csv
import fcntl
import getpass
import subprocess
import time
from collections import Counter
from datetime import datetime

from focus import BASE, OLD, OUT, PLAN, ROOT, atomic_json, check_result, digest, prepare, read


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def retry_args(depth, lr):
    assert (depth, lr) in {(9,.9), (10,.9), (11,.9), (11,1.)}
    runner = ["focus_run.sh",str(depth)] if lr == .9 else ["updated_run.sh","19"]
    return ["sbatch","--parsable","-p","gpu","--qos=normal","-N1","-n1","-c8","--mem=64G",
            "--gres=gpu:h100:1","--no-requeue","-t","04:15:00","-J",f"ulaw-c10-d{depth}-{round(lr*100)}",
            "-o","slurm-%j.out","/cfs/software/slurm/session.sbatch","bash",
            "reproduction/u10_law/"+runner[0], runner[1]]


def tick():
    record = read(BASE/"focus_jobs.json")
    assert record["plan"] == digest(PLAN)
    spec = read(PLAN)
    history_path = BASE/"focus_retries.json"
    history = read(history_path) if history_path.exists() else []
    ids = list(record["jobs"]) + [r["job"] for r in history]
    states = {}
    for line in command("sacct","-Xnj",",".join(ids),"-P","-o","JobID%80,State%32,Elapsed,AllocTRES%100,ExitCode").splitlines():
        job, state, elapsed, tres, code = line.split("|")
        states[job] = state.split()[0] if code=="0:0" or state!="COMPLETED" else "FAILED"
    queue = dict(line.split("|") for line in command(
        "squeue","-r","-u",getpass.getuser(),"-h","-o","%i|%T").splitlines())
    tasks, best = [], []
    for t in spec["tasks"]:
        d, lr = t["depth"], t["lr"]
        path = ROOT/t["result"]
        p = read(BASE/f"d{d}"/"plan.json")
        if t["archived"]:
            ident = dict(catalog=digest(OLD/"plan.json"), depth=d, group=7)
            job, state = read(path)["job"], "ARCHIVED"
        else:
            ident = dict(catalog=record["plan"] if lr == .9 else spec["updated"],
                         budget="c10", depth=d, group=9 if lr == .9 else 7)
            original = f'{record["array"]}_{d}' if lr == .9 else f'{record["retained"]["job"]}_19'
            assert record["jobs"][original] == d
            attempts = [r for r in history if r["original"] == original]
            job = attempts[-1]["job"] if attempts else original
            state = queue.get(job, states.get(job,"UNKNOWN"))
        cycle = path.parent/"cycle"
        pointer = cycle/"work/restart.json"
        update = read(pointer)["update"] if pointer.exists() else -1
        if path.exists():
            result = read(path)
            check_result(result, p, lr, ident)
            best.append(dict(C=p["C"], **result["best"]))
            stage = "scored"
        elif state == "PENDING":
            stage = "queued"
        elif state in {"PREEMPTED", "NODE_FAIL", "BOOT_FAIL", "TIMEOUT"} and len(attempts)<8:
            args = retry_args(d,lr)
            new = command(*args).split(";")[0]
            assert new.isdigit()
            history.append(dict(original=original, previous=job, job=new, command=args,
                                submitted=datetime.now().astimezone().isoformat(), update=update))
            atomic_json(history_path,history)
            job, state, stage = new, "SUBMITTED", "queued"
            print("Retry", original, new, flush=True)
        elif state == "RUNNING":
            stage = "scoring" if (cycle/"complete.json").exists() else "training"
        else:
            stage = state.lower()
        tasks.append(dict(**t, budget="c10", job=job, slurm=state, stage=stage, update=update,
                          epochs=p["whole"]-1))
    status = dict(updated=datetime.now().astimezone().isoformat(), plan=record["plan"],
                  paused_grid="paused_grid.json", stages=dict(Counter(t["stage"] for t in tasks)),tasks=tasks)
    atomic_json(OUT/"status.json",status)
    if len(best) != 6 or any(t["slurm"] not in {"COMPLETED","ARCHIVED"} for t in tasks):
        return False
    path = BASE/"focus_best_by_tuple.csv"
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(best[0]))
        writer.writeheader()
        writer.writerows(sorted(best,key=lambda r:r["calibration_nll"]))
    tmp.replace(path)
    print("All six scored",flush=True)
    return True


if __name__ == "__main__":
    with (OUT/"watch.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare()
        while True:
            try:
                if tick():
                    break
            except subprocess.CalledProcessError as e:
                print("Scheduler request failed",e,flush=True)
            time.sleep(120)
