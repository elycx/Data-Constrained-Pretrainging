"""Submit the independent runs and orchestrate dependent forks and scoring."""
import argparse
import fcntl
import os
import shlex
import subprocess
import time

from cim_common import ROOT, atomic_json, digest
from cycle_compare_c3e18 import OUT, PLAN, PREFIX, RECIPE_SCRIPT, folder_for, read_json

JOBS = OUT / "jobs.json"
STATUS = OUT / "status.json"
ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "RESIZING",
          "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "SIGNALING", "STAGE_OUT"}
SESSION = "/cfs/software/slurm/session.sbatch"


def worker_tasks(plan):
    tasks = {}
    for name, spec in plan["runs"].items():
        depend = [f"train:{PREFIX}"] if spec["mode"] == "fork" else []
        folder = folder_for(name, spec)
        if spec["mode"] == "prefix":
            wall, minimum = "01:20:00", "00:50:00"
        elif name.startswith("paper-m2") or name in {"shared-s0", "shared-s1"}:
            wall, minimum = "02:25:00", "01:20:00"
        else:
            wall, minimum = "01:50:00", "01:00:00"
        tasks[f"train:{name}"] = dict(path=folder/"complete.json", dependencies=depend, wall=wall, minimum=minimum)
    for name, case in plan["cases"].items():
        tasks[f"score:{name}"] = dict(path=OUT/"evaluation"/name/"scores.json",
                                     dependencies=[f"train:{run}" for run in case["runs"]],
                                     wall="00:50:00", minimum="00:25:00")
    return tasks


def submit(state, key, task=None, *, head=False):
    mode, _, name = key.partition(":")
    args = [mode] + ([name] if name else [])
    job_name = f"c3cmp-{name or mode}"
    command = ["sbatch", "--parsable", "-N1", "-n1", "-J", job_name,
               "-o", "slurm-%j.out", "--chdir", str(ROOT)]
    if mode == "watch":
        command.extend(["-p", "dev", "--qos=dev", "-c2", "--mem=8G", "-t", "08:00:00"])
    else:
        command.extend(["-p", "gpu", "--qos=normal", "-c8", "--mem=64G", "--gres=gpu:h100:1",
                        "-t", task["wall"], f'--time-min={task["minimum"]}', "--signal=TERM@180"])
    if head:
        command.extend([SESSION, "bash", RECIPE_SCRIPT, *args])
    else:
        command.append("--wrap="+shlex.join(["srun", "--cpu-bind=none", "bash", RECIPE_SCRIPT, *args]))
    response = subprocess.check_output(command, cwd=ROOT, text=True, timeout=45).strip()
    job = int(response.split(";")[0])
    entry = dict(id=job, command=command, submitted_at=time.time(), log=str(ROOT/f"slurm-{job}.out"))
    state["jobs"].setdefault(key, []).append(entry)
    atomic_json(JOBS, state)
    print("SUBMITTED", key, job, flush=True)


def launch(tasks):
    state = read_json(JOBS) if JOBS.exists() else dict(plan_sha256=digest(PLAN), jobs={},
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        environment="llmenv + project .venv")
    assert state["plan_sha256"] == digest(PLAN)
    for key, task in tasks.items():
        if key not in state["jobs"] and not task["dependencies"]:
            submit(state, key, task, head=True)
    if "watch" not in state["jobs"]:
        submit(state, "watch", head=True)


def terminal(entry):
    job = str(entry["id"])
    result = subprocess.run(["scontrol", "show", "job", job, "-o"], cwd=ROOT, text=True,
                            capture_output=True, timeout=30)
    if result.returncode == 0:
        info = dict(word.split("=", 1) for word in result.stdout.split() if "=" in word)
        state = info.get("JobState", "UNKNOWN")
        if state in ACTIVE:
            return None
        return dict(state=state, exit=info.get("ExitCode", ""), reason=info.get("Reason", ""))
    if "Invalid job id" in result.stderr and time.time()-entry["submitted_at"] > 180:
        return dict(state="PURGED", exit="", reason="")
    return None


def watch(tasks):
    state = read_json(JOBS)
    assert state["plan_sha256"] == digest(PLAN)
    while True:
        if (OUT/"paused.json").exists():
            return
        records = {}
        for key, task in tasks.items():
            attempts = state["jobs"].get(key, [])
            if task["path"].exists():
                records[key] = dict(state="complete", job=attempts[-1]["id"])
                continue
            missing = [dep for dep in task["dependencies"] if records[dep]["state"] != "complete"]
            if missing:
                records[key] = dict(state="waiting", dependencies=missing)
                continue
            end = terminal(attempts[-1]) if attempts else None
            if attempts and end is None:
                records[key] = dict(state="active", job=attempts[-1]["id"])
                continue
            if end and (len(attempts) >= 3 or end["state"] == "CANCELLED"):
                records[key] = dict(state="failed", job=attempts[-1]["id"], terminal=end)
                continue
            if end:
                attempts[-1]["terminal"] = end
            submit(state, key, task)
            records[key] = dict(state="active", job=state["jobs"][key][-1]["id"])
        if all(record["state"] == "complete" for record in records.values()):
            atomic_json(STATUS, dict(stage="report", tasks=records))
            subprocess.run(["python", "reproduction/cycle_compare_c3e18.py", "report"], cwd=ROOT, check=True)
            atomic_json(STATUS, dict(stage="complete", tasks=records))
            print("COMPLETE", OUT, flush=True)
            return
        if all(record["state"] != "active" for record in records.values()):
            atomic_json(STATUS, dict(stage="failed", tasks=records))
            raise SystemExit("No runnable tasks remain. See status.json for failures.")
        atomic_json(STATUS, dict(stage="running", tasks=records))
        time.sleep(45)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("launch", "watch"))
    args = parser.parse_args()
    plan = read_json(PLAN)
    tasks = worker_tasks(plan)
    lock_name = "launch.lock" if args.mode == "launch" else "watch.lock"
    with (OUT/lock_name).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        {"launch": launch, "watch": watch}[args.mode](tasks)


if __name__ == "__main__":
    main()
