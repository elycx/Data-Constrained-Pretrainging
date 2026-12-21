"""Track the Slurm experiment and resume it after infrastructure interruptions."""

import argparse
import fcntl
import os
import subprocess
import time

from paper_u40_c5e18 import OUT, ROOT, atomic_json, plan, read_json, sha256


RECEIPT = OUT / "jobs.json"
RETRYABLE = {"PREEMPTED", "NODE_FAIL", "BOOT_FAIL", "REVOKED", "TIMEOUT"}
COMMAND = [
    "sbatch", "--parsable", "-p", "gpu", "--qos=normal", "-J", "paper-u40-c5e18",
    "-N1", "-n1", "-c8", "--mem=64G", "--gres=gpu:h100:1", "-t", "12:00:00",
    "--signal=TERM@180", "/cfs/software/slurm/session.sbatch", "bash",
    "reproduction/slurm/paper_u40_c5e18.sh", "run",
]


def slurm(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True, timeout=25).strip()


def launch(record):
    number = int(slurm(*COMMAND).split(";")[0])
    record["jobs"].append(dict(id=number, command=COMMAND, log=str(ROOT / f"slurm-{number}.out"),
                               source_sha256=sha256(ROOT / "reproduction/paper_u40_c5e18.py"),
                               submitted_at=time.strftime("%Y-%m-%dT%H:%M:%S%z")))
    record["status"] = "submitted"
    atomic_json(RECEIPT, record)
    print("SUBMITTED", number, flush=True)


def accounting(number):
    listing = slurm("sacct", "-X", "-j", str(number), "-n", "-P",
                    "--format=JobID,State,ExitCode,Elapsed,AllocTRES")
    for line in listing.splitlines():
        job, state, exit_code, elapsed, resources = line.split("|")
        if job == str(number):
            return dict(state=state.split()[0].rstrip("+"), exit_code=exit_code,
                        elapsed=elapsed, allocated_resources=resources)
    return {}


def checkpoint_progress():
    committed = sorted((OUT / "snapshots").glob("cycle_*/snapshot.json"))
    if committed:
        return (len(committed), 0)
    prefix = OUT / "work" / "prefix_resume.pt"
    return (0, prefix.stat().st_mtime_ns if prefix.exists() else 0)


def watch(continue_after_failure, install_job):
    plan()
    with (OUT / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = read_json(RECEIPT) if RECEIPT.exists() else dict(plan_sha256=sha256(OUT / "plan.json"), jobs=[])
        assert record["plan_sha256"] == sha256(OUT / "plan.json")
        if record.get("status") == "complete":
            assert (OUT / "results.json").is_file()
            return
        if not record["jobs"] or (continue_after_failure and record.get("status") == "failed"):
            if install_job:
                print("WAITING_FOR_ENVIRONMENT", install_job, flush=True)
                while True:
                    result = accounting(install_job)
                    state = result.get("state")
                    if state == "COMPLETED" and result["exit_code"] == "0:0":
                        record["environment_job"] = dict(id=install_job, accounting=result,
                                                         log=str(ROOT / f"slurm-{install_job}.out"))
                        break
                    if state and state not in {"RUNNING", "PENDING", "COMPLETING", "CONFIGURING"}:
                        raise SystemExit(f"Environment job {install_job} stopped: {result}")
                    time.sleep(20)
            assert (ROOT / ".venv/paper-torch210.tar.zst").is_file()
            launch(record)
        previous_progress = checkpoint_progress()
        stagnant = 0
        while True:
            current = record["jobs"][-1]
            try:
                active = slurm("squeue", "-h", "-u", os.environ["USER"], "-o", "%i")
                if str(current["id"]) not in active.splitlines():
                    result = accounting(current["id"])
                    state = result.get("state")
                    if state and state not in {"RUNNING", "PENDING", "COMPLETING", "CONFIGURING"}:
                        current["accounting"] = result
                        if state == "COMPLETED" and result["exit_code"] == "0:0" and (OUT / "results.json").is_file():
                            record["status"] = "complete"
                            atomic_json(RECEIPT, record)
                            print("VERIFIED", current["id"], result, flush=True)
                            return
                        progress = checkpoint_progress()
                        stagnant = stagnant + 1 if progress == previous_progress else 0
                        previous_progress = progress
                        atomic_json(RECEIPT, record)
                        if state in RETRYABLE and stagnant < 3:
                            print("RESUBMIT", current["id"], result, "saved_progress", progress, flush=True)
                            launch(record)
                        else:
                            record["status"] = "failed"
                            atomic_json(RECEIPT, record)
                            raise SystemExit(f"Job {current['id']} stopped: {result}")
            except (OSError, subprocess.SubprocessError) as error:
                print("SLURM_QUERY_RETRY", error, flush=True)
            time.sleep(60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-after-failure", action="store_true")
    parser.add_argument("--install-job", type=int)
    args = parser.parse_args()
    watch(args.continue_after_failure, args.install_job)
