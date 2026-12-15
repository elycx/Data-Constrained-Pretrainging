"""Replay the frozen 1e18 grid in a new checkout without using live cluster job IDs."""
import argparse
import os
import shutil
from importlib.metadata import version
from pathlib import Path

import dense_search
from focus import BASE, GROUP, PLAN, SRC, check_result, digest, prepare, read
from plan import DATA


def check():
    if not __debug__:
        raise SystemExit("Run without -O so the trainer's checks are active")
    if not PLAN.is_file():
        raise SystemExit(f"Missing frozen plan: {PLAN}")
    prepare()
    spec = read(PLAN)
    for name, sha in spec["source"].items():
        assert digest(SRC/name) == sha, name
    p = read(BASE/"d9/plan.json")
    assert version("torch") == p["torch"]
    for split, meta in p["data"].items():
        assert digest(DATA/f"{split}.bin") == meta["sha256"], split
    if not shutil.which("zstd"):
        raise SystemExit("The zstd command is required")
    return spec["tasks"]


def run(action, slot, tasks):
    if not os.environ.get("SLURM_JOB_ID"):
        raise SystemExit("Use a Slurm GPU job for training and scoring")
    task = tasks[slot]
    depth = task["depth"]
    p = read(BASE/f"d{depth}"/"plan.json")
    group = GROUP if task["lr"] == .9 else p["groups"][7]
    assert (group["lr"], group["wd"]) == (task["lr"], task["wd"])
    dest = Path(os.environ["U10_REPLAY_DIR"]).resolve()/f"d{depth}"/group["id"]
    cycle = dest/"cycle"
    cycle.mkdir(parents=True, exist_ok=True)
    identity = dict(replay=digest(PLAN), depth=depth, group=group["index"])
    dense_search.study = lambda d, i: (p, group, dest, cycle, identity)
    print(action, depth, group, dest, flush=True)
    if action == "train":
        dense_search.train(depth, group["index"])
    else:
        dense_search.evaluate(depth, group["index"])
        result = read(dest/"results.json")
        check_result(result, p, task["lr"], identity)
        print(result["best"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "train", "score"))
    parser.add_argument("slot", type=int, nargs="?", choices=range(6))
    args = parser.parse_args()
    if args.action != "check" and args.slot is None:
        parser.error("Provide an array index from 0 to 5")
    tasks = check()
    if args.action != "check":
        run(args.action, args.slot, tasks)
