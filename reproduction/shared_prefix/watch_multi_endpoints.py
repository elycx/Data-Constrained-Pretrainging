"""Resume unfinished Slurm trajectories and render the greedy endpoint figure."""

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import subprocess
import time
from pathlib import Path

from multi_endpoints import endpoint_specs, trajectories
from multi_plan import OUT, ROOT, atomic_json, tasks
from multi_score import group_folder, stage_names

RECORD = OUT / "endpoint_jobs.json"
RUNNER = "reproduction/slurm/shared_prefix_endpoints.sh"
SESSION = "/cfs/software/slurm/session.sbatch"
PLOT = OUT / "loss_vs_shared_prefix_by_nk_budget.png"
RETRYABLE = {"PREEMPTED", "NODE_FAIL", "BOOT_FAIL", "TIMEOUT", "REVOKED"}


def slurm(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, timeout=45).strip()


def submit(record, phase, indexes, **metadata):
    common = ["sbatch", "--parsable", "-N1", "-n1"]
    plot = phase in {"progress", "full"}
    if plot:
        args = common + ["-J", f"pfxe-nk-{phase}", "-p", "dev", "--qos=dev", "-c4", "--mem=8G",
                         "-t", "01:00:00", SESSION, "bash", RUNNER, phase]
    else:
        cap = 9 if phase == "train" else 3
        hours = "10:00:00" if phase == "train" else "06:00:00"
        indexes_arg = ",".join(map(str, indexes))
        args = common + ["-J", f"pfxe-{phase}", "-p", "gpu", "--qos=normal", "-c8", "--mem=64G",
                         "--gres=gpu:h100:1", "-t", hours, f"--array={indexes_arg}%{cap}",
                         SESSION, "bash", RUNNER, phase]
    job = int(slurm(*args).split(";", 1)[0])
    record["jobs"].append(dict(phase=phase, job_id=job, indexes=indexes, command=args,
                               log=f"slurm-{job}.out" if plot else f"slurm-{job}_<index>.out", **metadata))
    atomic_json(RECORD, record)
    print("SUBMITTED", phase, job, indexes, flush=True)


def accounting(record):
    ids = ",".join(str(job["job_id"]) for job in record["jobs"])
    live = dict(line.split("|") for line in
                slurm("squeue", "-r", "-h", "-u", os.environ["USER"], "-o", "%i|%T").splitlines())
    terminal = {}
    for line in slurm("sacct", "-X", "-j", ids, "-n", "-P",
                      "--format=JobID%40,State%40,ExitCode").splitlines():
        job, state, exit_code = line.strip().split("|")
        terminal[job] = state.split()[0].rstrip("+"), exit_code
    latest = {(job["phase"], i): (str(job["job_id"]) if i is None else f"{job['job_id']}_{i}")
              for job in record["jobs"] for i in job["indexes"]}
    return live, terminal, latest


def retryable(job, state, code):
    if state in RETRYABLE or (state == "FAILED" and code.startswith("75:")):
        return True
    if state == "CANCELLED":
        path = ROOT / f"slurm-{job}.out"
        if path.is_file():
            with path.open("rb") as handle:
                handle.seek(max(0, path.stat().st_size - 8192))
                return b"DUE TO PREEMPTION" in handle.read().upper()
    return False


def advance(record):
    live, terminal, latest = accounting(record)
    running, eligible, failures = {}, {}, {}
    train_paths = [group_folder(spec) / stage / "complete.json" for spec, stage, _ in trajectories()]
    end_specs = endpoint_specs()
    end_paths = [group_folder(spec) / "scores.json" for spec in end_specs]
    inner_paths = [group_folder(spec) / "scores.json" for spec in tasks()]

    def work(phase, index, done, ready=True):
        job = latest.get((phase, index))
        if job in live or (job and job not in terminal):
            running.setdefault(phase, []).append((index, job, live.get(job, "AWAITING_ACCOUNTING")))
        elif not done and ready:
            if job is None or retryable(job, *terminal[job]):
                eligible.setdefault(phase, []).append(index)
                if job:
                    print("REQUEUE", phase, index, job, *terminal[job], flush=True)
            else:
                failures.setdefault(phase, []).append((index, job, *terminal[job]))

    for index, path in enumerate(train_paths):
        work("train", index, path.is_file())
    for index, (spec, path) in enumerate(zip(end_specs, end_paths, strict=True)):
        ready = all((group_folder(spec) / stage / "complete.json").is_file() for stage in stage_names(spec))
        work("score", index, path.is_file(), ready)
    for index, path in enumerate(inner_paths):
        work("score-interior", index, path.is_file())
    done = dict(trajectories=sum(p.is_file() for p in train_paths),
                endpoint_scores=sum(p.is_file() for p in end_paths),
                interior_scores=sum(p.is_file() for p in inner_paths))
    ready = done == dict(trajectories=len(train_paths), endpoint_scores=len(end_paths),
                         interior_scores=len(inner_paths))
    plot_job = latest.get(("full", None))
    plot_success = (plot_job in terminal and terminal[plot_job] == ("COMPLETED", "0:0")
                    and PLOT.is_file()
                    and str(PLOT) in (ROOT / f"slurm-{plot_job}.out").read_text())
    work("full", None, plot_success, ready)
    record.update(progress=done, outstanding=running, failures=failures,
                  updated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  status="complete" if plot_success and ready else "watching")
    atomic_json(RECORD, record)
    if plot_success and ready:
        print("COMPLETE", done, PLOT, flush=True)
        return True

    if eligible.get("train"):
        submit(record, "train", eligible["train"])
    score_slots = max(0, 3 - len(running.get("score", [])) - len(running.get("score-interior", [])))
    for phase in ("score-interior", "score"):
        batch = eligible.get(phase, [])[:score_slots]
        if batch:
            submit(record, phase, batch)
            score_slots -= len(batch)
    if eligible.get("full"):
        submit(record, "full", [None])
    else:
        completed_scores = done["endpoint_scores"] + done["interior_scores"]
        prior = [job for job in record["jobs"] if job["phase"] == "progress"]
        latest_progress = latest.get(("progress", None))
        progress_live = latest_progress and (latest_progress in live or latest_progress not in terminal)
        last_count = prior[-1]["score_count"] if prior else 0
        if not ready and not progress_live and completed_scores > last_count:
            submit(record, "progress", [None], score_count=completed_scores)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-train", type=int)
    args = parser.parse_args()
    with (OUT / "endpoint_watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if RECORD.is_file():
            record = json.loads(RECORD.read_text())
        else:
            assert args.initial_train is not None
            source_files = [RUNNER, "reproduction/shared_prefix/multi_endpoints.py",
                            "reproduction/shared_prefix/multi_train.py", "reproduction/shared_prefix/multi_plan.py",
                            "reproduction/shared_prefix/multi_score.py", "reproduction/shared_prefix/plot_multi_nk.py",
                            "reproduction/cim_high/cim_train.py", "reproduction/cim_high/cim_select.py", "upstream/train.py"]
            hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in source_files}
            record = dict(root=str(ROOT), commit=slurm("git", "rev-parse", "HEAD"), source_sha256=hashes,
                          environment=dict(conda="llmenv", virtualenv=".venv",
                                           packages={p: importlib.metadata.version(p) for p in ("numpy", "scipy", "torch")}),
                          jobs=[
                dict(phase="train", job_id=args.initial_train, indexes=list(range(len(trajectories()))),
                     command=["sbatch", "--parsable", "-J", "pfxe-train", "-p", "gpu", "--qos=normal",
                              "-N1", "-n1", "-c8", "--mem=64G", "--gres=gpu:h100:1", "-t", "10:00:00",
                              "--array=0-17%9", SESSION, "bash", RUNNER, "train"],
                     log=f"slurm-{args.initial_train}_<index>.out"),
                dict(phase="score-interior", job_id=39821, indexes=[0]),
                dict(phase="score-interior", job_id=39825, indexes=list(range(1, len(tasks())))),
            ])
        record["watch_pid"] = os.getpid()
        record["watcher_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        atomic_json(RECORD, record)
        while True:
            try:
                if advance(record):
                    return
            except (OSError, subprocess.SubprocessError) as exc:
                print("SLURM_CHECK_RETRY", exc, flush=True)
            time.sleep(60)


if __name__ == "__main__":
    main()
