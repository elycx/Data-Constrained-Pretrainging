"""Measure two-cycle snapshots at the neighboring model sizes on the equal-WD contour."""
import argparse
import csv
from pathlib import Path

from cim_common import DATA, E, L, ROOT, U, atomic_json, digest, targets_at
from cycle_compute_curve import (
    BUDGET, OUT as CURVE_OUT, SEED, WARMUP, training_hparams, train_cycles, two_cycle_batches,
)
from cycle_start_transfer import read_json, write_csv

OUT = ROOT / "reproduction/outputs/u20_c5e17_cycle_size_probe"
MODELS = ROOT / "reproduction/plans/u20_cim_high/models.csv"
DEPTHS = (7, 9)


def configuration(model, anchor):
    depth = int(model["depth"])
    n = int(model["N_paper"])
    assert int(model["width"]) == 64 * depth and int(model["heads"]) == depth
    row_flops = int(model["train_flops_per_padded_token"]) * L
    target = anchor["prefix_epochs"] * (n / anchor["N"]) ** (-.3978 / .66)
    epoch = int(target)
    estimated_row = epoch * E + round((target - epoch) * U / L)
    start = min(range(estimated_row - 2, estimated_row + 3), key=lambda row: abs(targets_at(row) - target * U))
    prefix_epochs = targets_at(start) / U
    ends, batches = two_cycle_batches(start)
    hparams = training_hparams(n, 2 * prefix_epochs)
    assert abs(hparams["wd"] - anchor["wd"]) < 1e-6
    assert WARMUP < next(i for i, (_, b) in enumerate(batches, 1) if b == start)
    assert ends[-1] * row_flops < BUDGET
    return dict(U=U, N=n, M=1, depth=depth, seed=SEED, reference_budget=BUDGET,
                prefix_flops=start * row_flops, actual_train_flops=ends[-1] * row_flops,
                prefix_rows=start, prefix_epochs=prefix_epochs, transfer_epochs=2 * prefix_epochs,
                reference_epochs=targets_at(BUDGET // row_flops) / U, cycle_ends=ends,
                second_epoch=targets_at(ends[-1]) / U, updates=len(batches), warmup_updates=WARMUP, **hparams)


def freeze_plan():
    anchor_path = CURVE_OUT / "prefix_+5/complete.json"
    anchor = read_json(anchor_path)
    spec = anchor["identity"]["spec"]
    data = anchor["identity"]["data"]
    assert spec["offset_pct"] == 5 and spec["seed"] == SEED and spec["warmup_updates"] == WARMUP
    assert spec["reference_budget"] == BUDGET and spec["U"] == U and spec["depth"] == 8
    assert spec["cycle_ends"] == [s["row"] for s in anchor["snapshots"]]
    assert data == read_json(DATA.parent / "data_manifest.json")
    for split, meta in data.items():
        data_file = DATA / f"{split}.bin"
        assert data_file.stat().st_size == 2 * meta["tokens"] and digest(data_file) == meta["sha256"]
    with MODELS.open() as file:
        cases = [configuration(m, spec) for m in csv.DictReader(file) if int(m["depth"]) in DEPTHS]
    assert [(case["N"], case["prefix_flops"]) for case in cases] == [
        (39_395_328, 237_069_988_910_727_168), (64_806_912, 289_569_043_119_734_784),
    ]
    atomic_json(OUT / "plan.json", dict(cases=cases, data=data, anchor_spec=spec,
                anchor_manifest=str(anchor_path), anchor_sha256=digest(anchor_path),
                anchor_snapshot=anchor["snapshots"][1],
                evaluation="Validation NLL of the second complete one-epoch cycle"))
    for case in cases:
        print(case, flush=True)


def train(depth):
    from cim_high import cim_train

    plan = read_json(OUT / "plan.json")
    spec = next(case for case in plan["cases"] if case["depth"] == depth)
    ends, batches = two_cycle_batches(spec["prefix_rows"])
    assert ends == spec["cycle_ends"] and len(batches) == spec["updates"]
    train_cycles(spec, batches, OUT / f"d{depth}", plan["data"], f"d{depth}",
                 cim_train, spec["reference_epochs"], (Path(__file__), MODELS, OUT / "plan.json"))


def report():
    import numpy as np

    plan = read_json(OUT / "plan.json")
    assert digest(Path(plan["anchor_manifest"])) == plan["anchor_sha256"]

    def checked_logp(snap):
        meta = snap["val"]
        path = Path(meta["path"])
        assert path.stat().st_size == 4 * meta["tokens"] and digest(path) == meta["sha256"]
        values = np.memmap(path, dtype=np.float32, mode="r")
        assert abs(-values.mean(dtype=np.float64) - meta["nll"]) < 1e-9
        return values

    reference = checked_logp(plan["anchor_snapshot"])
    ref_nll = plan["anchor_snapshot"]["val"]["nll"]
    starts = np.arange(0, len(reference), 32768)
    counts = np.diff(np.r_[starts, len(reference)])
    draws = np.random.default_rng(0).integers(0, len(counts), size=(2000, len(counts)))
    sampled_counts = counts[draws].sum(axis=1)
    results = []
    for spec in sorted([plan["anchor_spec"], *plan["cases"]], key=lambda case: case["N"]):
        depth = spec["depth"]
        if depth == plan["anchor_spec"]["depth"]:
            snapshot = plan["anchor_snapshot"]
        else:
            complete = read_json(OUT / f"d{depth}/complete.json")
            assert complete["identity"]["spec"] == spec and complete["identity"]["data"] == plan["data"]
            assert complete["updates"] == spec["updates"]
            assert [snap["row"] for snap in complete["snapshots"]] == spec["cycle_ends"]
            snapshot = complete["snapshots"][1]
        logp = checked_logp(snapshot)
        assert snapshot["epoch"] == spec["second_epoch"] and len(logp) == len(reference)
        block_deltas = np.add.reduceat(reference.astype(np.float64) - logp, starts)
        delta = float(block_deltas.sum() / len(reference))
        nll = snapshot["val"]["nll"]
        assert abs(delta - (nll - ref_nll)) < 1e-9
        low, high = np.quantile(block_deltas[draws].sum(axis=1) / sampled_counts, (.025, .975))
        results.append(dict(N=spec["N"], depth=depth, prefix_flops=spec["prefix_flops"],
                            actual_train_flops=spec["actual_train_flops"], prefix_epochs=spec["prefix_epochs"],
                            snapshot_epoch=snapshot["epoch"], transfer_epochs=spec["transfer_epochs"],
                            lr_multiplier=spec["lr_multiplier"], wd=spec["wd"], validation_nll=nll,
                            delta_vs_anchor=delta, delta_ci95_low=float(low), delta_ci95_high=float(high),
                            reused_anchor=depth == plan["anchor_spec"]["depth"]))
    write_csv(OUT / "comparison.csv", results)
    atomic_json(OUT / "summary.json", dict(points=results,
                bootstrap="2,000 paired draws of 32,768-token validation blocks, conditional on seed 0"))
    print("COMPLETE_REPORT", len(results), "points", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("plan", "train", "report"))
    parser.add_argument("depth", choices=DEPTHS, nargs="?", type=int)
    args = parser.parse_args()
    if args.command == "plan":
        freeze_plan()
    elif args.command == "train":
        train(args.depth)
    else:
        report()
