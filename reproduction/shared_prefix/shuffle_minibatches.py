"""Compare shuffled whole training minibatches to the existing shared-prefix controls."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import time

import numpy as np

from plan import DEPTH, E, OUT, ROOT, U, baseline_run, plan, recipe_schedule
from cim_common import DATA, atomic_json, digest

OUTPUT = OUT / "shuffle_minibatches"
FRACTIONS = (0, 10, 100)
DEVICE_BATCH = 40
SHUFFLE_SEED = 20261124
POOL_SIZE = 46


def specification(fraction):
    if fraction == 10:
        return plan(fraction)
    row, _ = baseline_run(fraction, 0)
    return dict(fraction=fraction, prefix_rows=0, prefix_epochs=0,
                recipe_rows=row["sequence_rows"], recipe_epochs=row["R"], N=row["N"])


def shuffle_positions(batches, seed):
    """Permute intact equal-size chunks within each data epoch."""
    groups = {}
    positions = np.arange(batches[-1][1])
    for start, stop in batches:
        for a in range(start, stop, DEVICE_BATCH):
            b = min(a+DEVICE_BATCH, stop)
            # Keep the partial data row and cross-epoch chunks at their original positions.
            if a//E == (b-1)//E and b % E:
                groups.setdefault((a//E, b-a), []).append(a)
    for (epoch, size), starts in groups.items():
        offsets = np.arange(size)
        rng = np.random.default_rng(np.random.SeedSequence([SHUFFLE_SEED, seed, epoch, size]))
        starts = np.asarray(starts)
        positions[starts[:, None]+offsets] = rng.permutation(starts)[:, None]+offsets
    return positions


def schedule_for_seed(spec, seed):
    from cim_train import Rows

    _, _, batches = recipe_schedule(spec)
    ordered = Rows(seed).ids(0, batches[-1][1])
    positions = shuffle_positions(batches, seed)
    shuffled = np.asarray(ordered)[positions]
    return [shuffled[a:b] for a, b in batches]


def run_training(fraction, folder, spec, deadline):
    import signal
    import torch
    import train as trainer

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert trainer.upstream(DEPTH, spec["recipe_epochs"])["device_batch_size"] == DEVICE_BATCH
    manifest = json.loads((DATA.parent/"data_manifest.json").read_text())
    for split, meta in manifest.items():
        path = DATA/f"{split}.bin"
        assert path.stat().st_size == meta["tokens"]*2 and digest(path) == meta["sha256"]
    identity = dict(spec=spec, data=manifest, minibatch_size=DEVICE_BATCH,
                    shuffle_seed=SHUFFLE_SEED,
                    code={str(p.relative_to(ROOT)): digest(p) for p in (
                        Path(__file__), Path(trainer.__file__),
                        ROOT/"reproduction/shared_prefix/plan.py", ROOT/"upstream/train.py",
                        ROOT/"reproduction/cim_high/cim_train.py",
                        ROOT/"reproduction/cim_high/cim_common.py")})
    path = folder/"identity.json"
    if path.exists():
        assert json.loads(path.read_text()) == identity, "Source or recipe changed during the run"
    else:
        atomic_json(path, identity)
    signal.signal(signal.SIGTERM, trainer.stop)
    prefix_state = None
    first = schedule_for_seed(spec, 0)
    if fraction == 10:
        trainer.stage(spec, "prefix", 0, None, deadline, run_root=folder, batch_ids=first)
        prefix_state = folder/"prefix/state.pt"
    trainer.stage(spec, "branch0", 0, prefix_state, deadline, run_root=folder,
                  batch_ids=first, keep_restart=False)
    if fraction != 100:
        trainer.stage(spec, "branch1", 1, prefix_state, deadline, run_root=folder,
                      batch_ids=schedule_for_seed(spec, 1), keep_restart=False)
    if prefix_state is not None:
        prefix_state.unlink(missing_ok=True)


def score(fraction, folder):
    from rescore_matched import RESULTS, evaluate, stratified
    from score import catalog

    old_candidates = stratified(catalog(fraction), POOL_SIZE)
    original_folder = OUT/"p10" if fraction == 10 else RESULTS/f"U{U}/d{DEPTH}/p{fraction:02d}"
    original = json.loads((original_folder/"matched/scores.json").read_text())
    if fraction == 10:
        assert old_candidates == json.loads((original_folder/"matched_candidates.json").read_text())
    stage_by_original = {
        baseline_run(fraction, seed)[0]["run_id"]: f"branch{seed}"
        for seed in ((0,) if fraction == 100 else (0, 1))
    }
    stages = ["branch0"] if fraction == 100 else ["branch0", "branch1"]
    if fraction == 10:
        stages.append("prefix")
    new_snaps = {stage: json.loads((folder/stage/"complete.json").read_text())["snapshots"]
                 for stage in stages}
    by_row = {(stage, snap["row"]): snap for stage, snaps in new_snaps.items() for snap in snaps}
    candidates = []
    for old in old_candidates:
        source = old["id"].split(":")[0]
        stage = stage_by_original.get(source, source)
        new = by_row[stage, old["row"]]
        assert (old["epoch"], old["update"]) == (new["epoch"], new["update"])
        for split in ("calib", "val"):
            assert old[split]["tokens"] == new[split]["tokens"]
            assert Path(new[split]["path"]).stat().st_size == new[split]["tokens"]*4
        candidates.append(dict(new, id=f"{stage}:row{new['row']}"))

    shuffled = evaluate(candidates, folder/"matched", dict(prefix=fraction, order="minibatch shuffle"))
    assert [(r["pool"], r["k_cap"]) for r in original] == [(r["pool"], r["k_cap"]) for r in shuffled]
    rows = [dict(prefix=fraction, k_cap=a["k_cap"], original_k=a["k"], shuffled_k=b["k"],
                 original_calibration_nll=a["calibration_nll"], shuffled_calibration_nll=b["calibration_nll"],
                 original_validation_nll=a["validation_nll"], shuffled_validation_nll=b["validation_nll"],
                 delta_validation_nll=b["validation_nll"]-a["validation_nll"])
            for a, b in zip(original, shuffled)]
    atomic_json(folder/"comparison.json", dict(rows=rows, original=str(original_folder/"matched/scores.json"),
               matched_ids=[dict(original=a["id"], shuffled=b["id"]) for a,b in zip(old_candidates,candidates)]))


def clean_temporary_caches(folder):
    # This rerun keeps comparison and fitting records. Data caches are scratch for scoring.
    for manifest in folder.glob("*/complete.json"):
        for snap in json.loads(manifest.read_text())["snapshots"]:
            for split in ("calib", "val"):
                path = Path(snap[split]["path"])
                assert path.parent == manifest.parent
                path.unlink(missing_ok=True)


def summarize():
    comparisons = [OUTPUT/f"p{fraction:02d}"/"comparison.json" for fraction in FRACTIONS]
    if not all(path.exists() for path in comparisons):
        return
    rows = [row for path in comparisons for row in json.loads(path.read_text())["rows"]]
    temp = OUTPUT/"comparison.csv.tmp"
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(OUTPUT/"comparison.csv")


def check():
    for fraction in FRACTIONS:
        spec = specification(fraction)
        _, _, batches = recipe_schedule(spec)
        positions = shuffle_positions(batches, 0)
        assert not np.array_equal(positions, np.arange(len(positions)))
        assert not np.array_equal(positions, shuffle_positions(batches, 1))
        for start, stop in batches:
            for a in range(start, stop, DEVICE_BATCH):
                b = min(a+DEVICE_BATCH, stop)
                assert np.all(np.diff(positions[a:b]) == 1)
                assert positions[a]//E == a//E
        assert np.array_equal(np.sort(positions), np.arange(len(positions)))
        assert np.array_equal(positions[E-1::E], np.arange(E-1,len(positions),E))
        print("CHECK", fraction, spec["recipe_epochs"], len(batches), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fraction", choices=("check", *map(str,FRACTIONS)))
    args = parser.parse_args()
    assert (U, DEPTH) == (20_000_000, 9)
    if args.fraction == "check":
        check()
        return
    fraction = int(args.fraction)
    folder = OUTPUT/f"p{fraction:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (folder/"comparison.json").exists():
            spec = specification(fraction)
            run_training(fraction, folder, spec, time.monotonic()+9000)
            score(fraction, folder)
        clean_temporary_caches(folder)
    with (OUTPUT/"report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        summarize()
    print("COMPARISON_COMPLETE", fraction, flush=True)


if __name__ == "__main__":
    main()
