"""Test the two-cycle snapshots at compute levels inverted from paper Eq. (3)."""
import argparse
import csv
from pathlib import Path

from cim_common import DATA, E, L, ROOT, U, atomic_json, digest, targets_at
from cycle_compute_curve import BUDGET, SEED, WARMUP, training_hparams, train_cycles, two_cycle_batches
from cycle_size_probe import MODELS, OUT as EQUAL_WD_OUT
from cycle_start_transfer import read_json, write_csv

OUT = ROOT / "reproduction/outputs/u20_c5e17_cycle_size_paper_probe"
PAPER_ROOTS = {7: (39_395_328, 21.003248600541127), 9: (64_806_912, 37.1132341625435)}


def configuration(model):
    depth = int(model["depth"])
    n, target = PAPER_ROOTS[depth]
    assert int(model["N_paper"]) == n
    assert int(model["width"]) == 64 * depth and int(model["heads"]) == depth
    row_flops = int(model["train_flops_per_padded_token"]) * L
    full_epochs = int(target)
    row = full_epochs * E + round((target - full_epochs) * U / L)
    start = min(range(row - 2, row + 3), key=lambda q: abs(targets_at(q) - target * U))
    prefix_epochs = targets_at(start) / U
    ends, batches = two_cycle_batches(start)
    assert WARMUP < next(i for i, (_, b) in enumerate(batches, 1) if b == start)
    assert ends[-1] * row_flops < BUDGET
    return dict(U=U, N=n, M=1, depth=depth, seed=SEED, reference_budget=BUDGET,
                paper_budget=6 * n * U * target, paper_optimal_epochs=target,
                prefix_flops=start * row_flops, actual_train_flops=ends[-1] * row_flops,
                prefix_rows=start, prefix_epochs=prefix_epochs, transfer_epochs=2 * prefix_epochs,
                reference_epochs=targets_at(BUDGET // row_flops) / U, cycle_ends=ends,
                second_epoch=targets_at(ends[-1]) / U, updates=len(batches), warmup_updates=WARMUP,
                **training_hparams(n, 2 * prefix_epochs))


def freeze_plan():
    previous = read_json(EQUAL_WD_OUT / "plan.json")
    data = read_json(DATA.parent / "data_manifest.json")
    assert data == previous["data"]
    for split, meta in data.items():
        path = DATA / f"{split}.bin"
        assert path.stat().st_size == meta["tokens"] * 2 and digest(path) == meta["sha256"]
    with MODELS.open() as file:
        cases = [configuration(model) for model in csv.DictReader(file)
                 if int(model["depth"]) in PAPER_ROOTS]
    assert [case["depth"] for case in cases] == list(PAPER_ROOTS)
    references = {}
    for case in cases:
        depth = case["depth"]
        path = EQUAL_WD_OUT / f"d{depth}/complete.json"
        complete = read_json(path)
        old = complete["identity"]["spec"]
        assert complete["identity"]["data"] == data and old["N"] == case["N"] and old["seed"] == SEED
        references[str(depth)] = dict(manifest=str(path), sha256=digest(path), prefix_flops=old["prefix_flops"])
        print(case, flush=True)
    atomic_json(OUT / "plan.json", dict(cases=cases, data=data, references=references,
                selection="Invert the multi-epoch optimum of arXiv:2610.37842 Eq. (3) at M=1. "
                          "Use paper R as the number of pre-cycle epochs.",
                evaluation="Validation NLL of the second complete one-epoch cycle"))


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

    def checked_logp(meta):
        path = Path(meta["path"])
        assert path.stat().st_size == 4 * meta["tokens"] and digest(path) == meta["sha256"]
        values = np.memmap(path, dtype=np.float32, mode="r")
        assert abs(-values.mean(dtype=np.float64) - meta["nll"]) < 1e-9
        return values

    plan = read_json(OUT / "plan.json")
    results = []
    for spec in plan["cases"]:
        depth = spec["depth"]
        complete = read_json(OUT / f"d{depth}/complete.json")
        assert complete["identity"]["spec"] == spec and complete["identity"]["data"] == plan["data"]
        assert complete["updates"] == spec["updates"]
        assert [snap["row"] for snap in complete["snapshots"]] == spec["cycle_ends"]
        second = complete["snapshots"][1]
        assert second["epoch"] == spec["second_epoch"]
        reference = plan["references"][str(depth)]
        reference_path = Path(reference["manifest"])
        assert digest(reference_path) == reference["sha256"]
        old_val = read_json(reference_path)["snapshots"][1]["val"]
        new = checked_logp(second["val"])
        old = checked_logp(old_val)
        assert len(new) == len(old)
        delta = float(np.mean(old.astype(np.float64) - new))
        assert abs(delta - (second["val"]["nll"] - old_val["nll"])) < 1e-9
        results.append(dict(N=spec["N"], depth=depth, paper_budget=spec["paper_budget"],
                            prefix_flops=spec["prefix_flops"], actual_train_flops=spec["actual_train_flops"],
                            prefix_epochs=spec["prefix_epochs"], snapshot_epoch=second["epoch"],
                            transfer_epochs=spec["transfer_epochs"], lr_multiplier=spec["lr_multiplier"],
                            wd=spec["wd"], validation_nll=second["val"]["nll"],
                            equal_wd_prefix_flops=reference["prefix_flops"],
                            equal_wd_validation_nll=old_val["nll"], delta_vs_equal_wd=delta))
    write_csv(OUT / "comparison.csv", results)
    atomic_json(OUT / "summary.json", dict(points=results))
    print("COMPLETE_REPORT", len(results), "points", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("plan", "train", "report"))
    parser.add_argument("depth", choices=tuple(PAPER_ROOTS), nargs="?", type=int)
    args = parser.parse_args()
    if args.command == "plan":
        freeze_plan()
    elif args.command == "train":
        train(args.depth)
    else:
        report()
