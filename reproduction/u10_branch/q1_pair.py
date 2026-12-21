"""Two independent copies of the calibration winner at half the target training budget."""
import csv
import fcntl
import gc
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile

import q1_joint as q
from q1_joint import read, atomic_json, digest

U20 = os.getenv("Q1_PAIR_U", "10") == "20"
if U20:
    q.BUDGET["double"] = (20_000_000, 2*10**18)
    CASES = [("u20", 12, 115, 85, 90, 35), ("double", 12, 115, 85, 90, 35)]
else:
    CASES = [("half", 9, 115, 82, 90, 35), ("u10", 9, 140, 61, 85, 40)]
OUT = q.OUT.parent / ("q1_pair_u20" if U20 else "q1_pair")
HALF, FULL = [q.config(*case)["key"] for case in CASES]


def plan():
    with (q.OUT / "fit/observations_absolute.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if int(r["U"]) == q.BUDGET[CASES[0][0]][0] and float(r["q"]) == 1]
    configs = []
    for key, args in zip((HALF, FULL), CASES):
        c = q.config(*args)
        q.verify(c)
        assert c == read(q.OUT / key / "config.json") and c["reuse"] == 0
        r = q.audit(c)
        pool = [row for row in rows if int(row["C"]) == c["C"]]
        best = min(pool, key=lambda row: float(row["cal"]))
        assert best["key"] == key and float(best["cal"]) == r["calibration_nll"]
        configs.append(c)
        print(key, len(pool), c["epochs"], c["flops"], r["validation_nll"])
    half, full = configs
    assert half["data"] == full["data"] and half["N"] == full["N"]
    assert 2*half["C"] == full["C"] and full["rows"] - 2*half["rows"] in (0, 1)
    assert (2*half["rows"] + full["rows"] % 2) // full["E"] == full["epochs"]
    if U20:
        assert 2*half["flops"] == full["flops"] and (half["epochs"], full["epochs"]) == (59, 119)
    assert shutil.which("zstd")
    for k, meta in half["data"].items():
        assert (q.data(half["U"]) / f"{k}.bin").stat().st_size == 2*meta["tokens"]
    return half


def run(seed):
    import torch
    from cycle_grid import runtime as rt

    assert seed in (0, 1)
    job = os.environ["SLURM_JOB_ID"]
    c = dict(plan(), seed=seed, key=f"seed{seed}")
    folder = OUT / c["key"]
    folder.mkdir(parents=True, exist_ok=True)
    for k, meta in c["data"].items():
        assert digest(q.data(c["U"]) / f"{k}.bin") == meta["sha256"]
    with (folder / "lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / "comparison.json").exists():
            return
        if not (folder / "complete.json").exists():
            # Both dev jobs run on the same host. Keep packs until joint scoring succeeds.
            scratch = Path("/tmp")
            assert shutil.disk_usage(scratch).free > 14 * 2**30
            pointer = folder / "restart_location.json"
            if pointer.exists():
                location = read(pointer)
                assert location["host"] == socket.gethostname()
                pack = Path(location["path"])
                assert pack.is_dir()
            else:
                pack = Path(tempfile.mkdtemp(dir=scratch, prefix=f"xcyle_pair_{job}_"))
                atomic_json(pointer, dict(host=socket.gethostname(), path=str(pack)))
            attempt = Path(tempfile.mkdtemp(dir=folder, prefix=f"attempt_{job}_"))
            atomic_json(attempt / "location.json", read(pointer))
            print("TRAIN", seed, job, torch.__version__, torch.cuda.get_device_name(), pack)
            from q1_pair_train import train
            prior = None if U20 else next(folder.glob(f"attempt_{163914+seed}_*"), None)
            train(c, attempt, pack, prior, checkpoint_every=4 if U20 else 10)
            gc.collect()
            torch.cuda.empty_cache()
            rec = read(attempt / "complete.json")
            assert rec["config"] == c and len(rec["snapshots"]) == c["epochs"]
            for split in rt.SPLITS:
                assert rt.pack_path(pack, split).stat().st_size == sum(s[split]["bytes"] for s in rec["snapshots"])
            atomic_json(folder / "complete.json", dict(rec, **read(attempt / "location.json")))
        assert read(folder / "complete.json")["config"] == c
    with (OUT / "score.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (OUT / "comparison.json").exists():
            return
        files = [OUT / f"seed{i}/complete.json" for i in range(2)]
        if all(p.exists() for p in files):
            from q1_pair_score import compare
            records = [read(p) for p in files]
            assert all(r["host"] == socket.gethostname() for r in records)
            compare(OUT, q.OUT, HALF, FULL, records)
            assert (OUT / "comparison.json").is_file()
            if U20:
                from q1_pair_archive import archive
                archive(OUT, records)
                return
            for r in records:
                pack = Path(r["path"])
                assert pack.parent == Path("/tmp") and pack.name.startswith("xcyle_pair_")
                rt.release_scratch(pack)
                (pack / "work").rmdir()
                pack.rmdir()
            # Clean only temporary frames created by this experiment's interrupted runs.
            for old in OUT.glob("seed*/attempt_16391[45]_*/location.json"):
                pack = Path(read(old)["path"])
                if pack.is_dir() and pack.parent == Path("/tmp") and pack.name.startswith("xcyle_pair_16391"):
                    for split in rt.SPLITS:
                        rt.pack_path(pack, split).unlink(missing_ok=True)
                    pack.rmdir()
        else:
            print("VERIFIED trajectory", seed, "joint scoring runs in the last finishing job")


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        plan()
    else:
        run(int(sys.argv[1]))
