"""Sweep training compute at fixed model size and score the second cycle."""
import argparse
import csv
from pathlib import Path

from cim_common import DATA, E, L, ROOT, U, atomic_json, digest, targets_at
from cycle_compute_curve import (
    BUDGET, OUT as CURVE_OUT, SEED, WARMUP, training_hparams, train_cycles, two_cycle_batches,
)
from cycle_size_paper_probe import OUT as PAPER_OUT
from cycle_size_probe import MODELS, OUT as SIZE_OUT
from cycle_start_transfer import BASELINE, MODEL, read_json, write_csv

OUT = ROOT / "reproduction/outputs/u20_c5e17_cycle_budget_sweep"
PLAN = OUT / "plan.json"
PREFIX_EPOCHS = {7: (35, 52, 62), 8: (37, 39, 44), 9: (27, 35, 45)}
REASONS = {
    7: "Fill the gap between 21 and 44 prefix epochs; sample two higher budgets to look for a reversal.",
    8: "Sample both sides of the existing minimum near 38 prefix epochs; extend the high-compute side.",
    9: "Fill the gap between the near-tied points at 33 and 37 epochs; probe both outer sides.",
}


def configuration(model, prefix_epochs):
    depth = int(model["depth"])
    n = int(model["N_paper"])
    assert int(model["width"]) == 64 * depth and int(model["heads"]) == depth
    row_flops = L * int(model["train_flops_per_padded_token"])
    start = prefix_epochs * E
    ends, batches = two_cycle_batches(start)
    assert targets_at(start) == prefix_epochs * U
    assert WARMUP < next(i for i, (_, stop) in enumerate(batches, 1) if stop == start)
    assert ends[-1] * row_flops < BUDGET
    return dict(U=U, N=n, M=1, k=1, depth=depth, seed=SEED, reference_budget=BUDGET,
                prefix_flops=start * row_flops, actual_train_flops=ends[-1] * row_flops,
                prefix_rows=start, prefix_epochs=prefix_epochs, transfer_epochs=2 * prefix_epochs,
                reference_epochs=targets_at(BUDGET // row_flops) / U, cycle_ends=ends,
                second_epoch=targets_at(ends[-1]) / U, updates=len(batches), warmup_updates=WARMUP,
                **training_hparams(n, 2 * prefix_epochs))


def historical_paths():
    return [
        (8, CURVE_OUT / "prefix_-10/complete.json"),
        (8, CURVE_OUT / "prefix_-5/complete.json"),
        (8, BASELINE / "complete.json"),
        (8, CURVE_OUT / "prefix_+5/complete.json"),
        (8, CURVE_OUT / "prefix_+10/complete.json"),
        *((d, root / f"d{d}/complete.json") for d in (7, 9) for root in (SIZE_OUT, PAPER_OUT)),
    ]


def historical_spec(path, complete, data, depth):
    identity = complete["identity"]
    if path.parent == BASELINE:
        reference = identity["common"]
        recipe = reference["recipe"]
        assert identity["cycle_peak"] == 1 and reference["data"] == data
        spec = next(case for case in read_json(CURVE_OUT / "plan.json")["cases"] if case["offset_pct"] == 0)
        assert recipe["prefix_rows"] == spec["prefix_rows"] and recipe["seed"] == SEED
    else:
        assert identity["data"] == data
        spec = identity["spec"]
    assert spec["depth"] == depth and spec["seed"] == SEED and spec["U"] == U
    assert [item["row"] for item in complete["snapshots"][:2]] == spec["cycle_ends"]
    return spec


def freeze_plan():
    data = read_json(DATA.parent / "data_manifest.json")
    for split, meta in data.items():
        path = DATA / f"{split}.bin"
        assert path.stat().st_size == 2 * meta["tokens"] and digest(path) == meta["sha256"]
    with MODELS.open() as file:
        models = {int(row["depth"]): row for row in csv.DictReader(file)}
    models[8] = MODEL
    cases = [configuration(models[d], r) for d, epochs in PREFIX_EPOCHS.items() for r in epochs]
    history = []
    for depth, path in historical_paths():
        complete = read_json(path)
        spec = historical_spec(path, complete, data, depth)
        assert spec["N"] == int(models[depth]["N_paper"])
        history.append(dict(path=str(path), sha256=digest(path), spec=spec))
    plan = dict(cases=cases, history=history, data=data, reasons={str(d): s for d, s in REASONS.items()},
                evaluation="Validation NLL of the second complete one-epoch cycle, k=1.",
                compute="Actual FLOPs through that snapshot, including both cycles.")
    if PLAN.exists():
        assert read_json(PLAN) == plan, "Existing sweep plan differs"
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(PLAN, plan)
    for i, case in enumerate(cases):
        print(i, case["depth"], case["prefix_epochs"], case["actual_train_flops"], case["updates"])


def case_label(spec):
    return f'd{spec["depth"]}-r{spec["prefix_epochs"]}'


def train(index):
    plan = read_json(PLAN)
    spec = plan["cases"][index]
    if spec["depth"] == 8:
        import cim_train
    else:
        from cim_high import cim_train

    ends, batches = two_cycle_batches(spec["prefix_rows"])
    assert ends == spec["cycle_ends"] and len(batches) == spec["updates"]
    label = case_label(spec)
    train_cycles(spec, batches, OUT / label, plan["data"], label, cim_train,
                 spec["reference_epochs"], (Path(__file__), MODELS, PLAN), calibration=True)


def result(spec, complete, path, source):
    import numpy as np

    snap = complete["snapshots"][1]
    assert snap["row"] == spec["cycle_ends"][1] and snap["epoch"] == spec["second_epoch"]
    meta = snap["val"]
    val_path = Path(meta["path"])
    assert val_path.stat().st_size == 4 * meta["tokens"] and digest(val_path) == meta["sha256"]
    logp = np.memmap(val_path, dtype=np.float32, mode="r")
    assert np.isfinite(logp).all()
    blocks = np.add.reduceat(logp, np.arange(0, len(logp), 32768), dtype=np.float64)
    assert abs(-blocks.sum() / len(logp) - meta["nll"]) < 1e-9
    row = dict(depth=spec["depth"], N=spec["N"], k=1, seed=spec["seed"], source=source,
               prefix_epochs=spec["prefix_epochs"], snapshot_epoch=spec["second_epoch"],
               transfer_epochs=spec["transfer_epochs"], prefix_flops=spec["prefix_flops"],
               actual_train_flops=spec["actual_train_flops"], wd=spec["wd"],
               lr_multiplier=spec["lr_multiplier"], validation_nll=meta["nll"], manifest=str(path))
    return row, blocks, len(logp)


def report():
    import numpy as np

    plan = read_json(PLAN)
    points = []
    for spec in plan["cases"]:
        path = OUT / case_label(spec) / "complete.json"
        complete = read_json(path)
        assert complete["identity"]["spec"] == spec and complete["identity"]["data"] == plan["data"]
        assert complete["updates"] == spec["updates"]
        assert [snap["row"] for snap in complete["snapshots"]] == spec["cycle_ends"]
        points.append(result(spec, complete, path, "new"))
    for entry in plan["history"]:
        path = Path(entry["path"])
        assert digest(path) == entry["sha256"]
        points.append(result(entry["spec"], read_json(path), path, "previous"))

    assert len({size for _, _, size in points}) == 1
    tokens = points[0][2]
    counts = np.diff(np.r_[np.arange(0, tokens, 32768), tokens])
    draws = np.random.default_rng(0).integers(0, len(counts), size=(2000, len(counts)))
    sampled_counts = counts[draws].sum(axis=1)
    rows, summary = [], []
    for depth in PREFIX_EPOCHS:
        ordered = sorted(((row, blocks) for row, blocks, _ in points if row["depth"] == depth),
                         key=lambda item: item[0]["actual_train_flops"])
        index = min(range(len(ordered)), key=lambda i: ordered[i][0]["validation_nll"])
        best, best_blocks = ordered[index]
        for row, blocks in ordered:
            delta = best_blocks - blocks
            low, high = np.quantile(delta[draws].sum(axis=1) / sampled_counts, (.025, .975))
            row.update(delta_from_best=row["validation_nll"] - best["validation_nll"],
                       delta_ci95_low=float(low), delta_ci95_high=float(high))
            rows.append(row)
        left = ordered[index - 1][0] if index else None
        right = ordered[index + 1][0] if index + 1 < len(ordered) else None
        summary.append(dict(depth=depth, best=best, nearest_lower=left, nearest_higher=right,
                            interior_minimum=left is not None and right is not None))
    write_csv(OUT / "comparison.csv", rows)
    atomic_json(OUT / "summary.json", dict(depths=summary, new_points=len(plan["cases"]),
                previous_points=len(plan["history"]), bootstrap="Paired 32768-token validation blocks, "
                "conditional on seed 0 and the observed best point at each depth."))
    plot(rows)
    print("COMPLETE_REPORT", len(rows), "points", flush=True)


def plot(rows):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for ax, depth in zip(axes, PREFIX_EPOCHS):
        points = [row for row in rows if row["depth"] == depth]
        ax.plot([p["actual_train_flops"] / 1e17 for p in points],
                [p["validation_nll"] for p in points], color="#9aacc0", lw=1)
        for source, label, marker, color in (
            ("previous", "Previous", "o", "#405c78"), ("new", "New sweep", "s", "#ab4b21")
        ):
            subset = [p for p in points if p["source"] == source]
            ax.scatter([p["actual_train_flops"] / 1e17 for p in subset],
                       [p["validation_nll"] for p in subset], label=label, marker=marker, color=color)
        ax.set(title=f"d{depth} ({points[0]['N'] / 1e6:.1f}M)", xlabel=r"Training FLOPs ($10^{17}$)")
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("Validation NLL (k=1)")
    axes[0].legend(frameon=False)
    fig.savefig(OUT / "curve.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    commands.add_parser("train").add_argument("index", type=int, choices=range(9))
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "plan":
        freeze_plan()
    elif args.command == "train":
        train(args.index)
    else:
        report()
