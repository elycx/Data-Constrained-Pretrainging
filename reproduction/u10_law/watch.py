"""Track initial arrays and restart interrupted experiments from their saved state."""
import fcntl
import getpass
import math
import re
import subprocess
import time
from collections import Counter
from datetime import datetime

from experiment import OUT, atomic_json, read


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def tick():
    if (OUT/"paused_grid.json").exists():
        raise SystemExit("Original grid paused. Use focus_watch.py for the six 1e18 configurations.")
    plan = read(OUT / "plan.json")
    arrays = read(OUT / "submissions.json")
    jobs = {i: f'{a["job"]}_{i}' for a in arrays for i in a["indices"]}
    revised = read(OUT/"updated_grid.json")
    jobs = {i:jobs[i] for i in revised["kept_indices"]}
    offset = len(plan["tasks"])
    extra = read(OUT/"supplement_submissions.json")
    jobs.update({offset+i:f'{a["job"]}_{i}' for a in extra for i in a["indices"]})
    arrays = arrays + extra
    tasks = plan["tasks"] + revised["extra_tasks"]
    retries = OUT / "retries.json"
    history = read(retries) if retries.exists() else []
    for row in history:
        jobs[row["index"]] = row["job"]
    job_ids = [a["job"] for a in arrays + history]
    accounting = command("sacct", "-Xnj", ",".join(job_ids), "-P", "-o",
                         "JobID%90,State%35,ElapsedRaw,AllocTRES%100")
    states = {}
    seconds = 0
    for line in accounting.splitlines():
        job, state, elapsed, tres = line.split("|")
        states[job] = state.split()[0]
        if "gres/gpu=1" in tres:
            seconds += int(elapsed)
    queue = dict(line.split("|") for line in command(
        "squeue", "-r", "-u", getpass.getuser(), "-h", "-o", "%i|%T").splitlines())
    status = []
    for i in sorted(jobs):
        t = tasks[i]
        tag, depth, group = t["budget"], t["depth"], t["group"]
        base = OUT / tag / f"d{depth}"
        p = read(base / "plan.json")
        dest = base / p["groups"][group]["id"]
        restart = dest / "cycle/work/restart.json"
        update = read(restart)["update"] if restart.exists() else -1
        stage = ("scored" if (dest / "results.json").exists() else
                 "scoring" if (dest / "cycle/complete.json").exists() else
                 "training" if update >= 0 else "waiting")
        job = jobs[i]
        state = queue.get(job, states.get(job, "unknown"))
        if state=="PENDING" and stage!="scored":
            stage="queued"
        status.append(dict(index=i, **t, job=job, stage=stage, update=update,
                           epochs=p["whole"]-1, slurm=state))
        if (stage == "scored" or job in queue or
            state not in {"PREEMPTED", "NODE_FAIL", "BOOT_FAIL", "TIMEOUT"}):
            continue
        if sum(h["index"] == i for h in history) >= 8:
            print("Inspect repeated interruptions", job, i, flush=True)
            continue
        remaining = 0 if stage == "scoring" else max(0, p["whole"]-1-max(0, update))
        speed = {8:.76, 9:.93, 10:1.1, 11:1.3, 12:1.55, 13:1.8}[depth]
        minutes = min(585, math.ceil(remaining*speed) + (90 if tag=="c20" else 35))
        args = ["-N1","-n1","-c8","--mem="+("96G" if tag=="c20" else "60G"),
                "--gres=gpu:h100:1","--no-requeue","-t",str(minutes),"-J",f"ulaw-{i}",
                "-o","slurm-%j.out","/cfs/software/slurm/session.sbatch",
                "bash","reproduction/u10_law/"+("run.sh" if i<offset else "updated_run.sh"),
                str(i if i<offset else i-offset)]
        estimates = []
        for part, qos in (("dev","dev"),("gpu","normal")):
            test = subprocess.run(["sbatch","--test-only","-p",part,"--qos="+qos,*args],
                                  text=True, capture_output=True)
            when = re.search(r"to start at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)",test.stderr+test.stdout)
            estimates.append((when[1] if when else "9999", part, qos))
        _, part, qos = min(estimates)
        args = ["sbatch","--parsable","-p",part,"--qos="+qos,*args]
        new = command(*args).split(";")[0]
        assert new.isdigit()
        history.append(dict(index=i, job=new, previous=job, command=args,
                            submitted=datetime.now().astimezone().isoformat()))
        atomic_json(retries, history)
        print("Resumed", i, job, state, update, new, flush=True)
    counts = Counter(row["stage"] for row in status)
    atomic_json(OUT/"status.json", dict(updated=datetime.now().astimezone().isoformat(),
                 stages=dict(counts), gpu_hours=seconds/3600, tasks=status))
    for tag in ("c05","c10","c20"):
        subset = [r for r in status if r["budget"]==tag]
        if all(r["stage"]=="scored" for r in subset) and not (OUT/tag/"best_by_tuple.csv").exists():
            from fit import data, write_csv
            rows, _ = data([tag])
            write_csv(tag+"/best_by_tuple.csv", sorted(rows,key=lambda r:r["calibration_nll"]))
    return counts["scored"] == len(jobs) and all(s["job"] not in queue for s in status)


if __name__ == "__main__":
    with (OUT/"watch.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                if tick():
                    from fit import main
                    main()
                    break
            except subprocess.CalledProcessError as e:
                print("Scheduler request failed", e, flush=True)
            time.sleep(120)
