"""Compare the swept and paper-prescribed runs at the same inference budgets."""
import argparse
from pathlib import Path

import numpy as np

from cim_common import atomic_json, digest
from cim_fine.cim_select import SOLVER, paper
from cim_select import mixture_audit
from cycle_budget_1e18 import BUDGET, DEPTHS, OUT, PLAN, read_json, write_csv
from cycle_start_transfer_score import ProgressFits, compare


def load_candidates(case, plan):
    candidates, hashes, two_cycle_nll = [], [], []
    total_flops = 0
    for spec in case["trajectories"]:
        folder = OUT / f'{case["case"]}-s{spec["seed"]}'
        manifest = folder / "complete.json"
        run = read_json(manifest)
        assert run["identity"]["spec"] == spec and run["identity"]["data"] == plan["data"]
        assert run["updates"] == spec["updates"]
        snapshots = run["snapshots"]
        assert [snap["row"] for snap in snapshots] == spec["cycle_ends"][:spec["complete_cycles"]]
        assert len(snapshots) == spec["complete_cycles"]
        hashes.append(digest(manifest))
        two_cycle_nll.append(snapshots[1]["val"]["nll"])
        total_flops += spec["actual_train_flops"]
        for i, snap in enumerate(snapshots):
            for split in ("calib", "val"):
                meta = snap[split]
                path = Path(meta["path"])
                assert path.stat().st_size == 4 * meta["tokens"] and digest(path) == meta["sha256"]
            candidates.append(dict(snap, seed=spec["seed"], age=len(snapshots) - i - 1,
                                   id=f'{case["case"]}:s{spec["seed"]}:c{i + 1}'))
    assert 0 <= BUDGET - total_flops < len(hashes) * case["trajectories"][0]["row_flops"]
    return candidates, hashes, two_cycle_nll, total_flops


def score(index):
    plan = read_json(PLAN)
    case = plan["cases"][index]
    config = case["trajectories"][0]
    candidates, hashes, two_cycle_nll, total_flops = load_candidates(case, plan)
    folder = OUT / "scoring" / case["case"]
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / "scores.json"
    manifest = dict(training_sha256=hashes, plan_sha256=digest(PLAN), solver=SOLVER,
                    scoring_sha256=digest(Path(__file__)))
    if destination.exists():
        assert read_json(destination)["manifest"] == manifest
        print("PRESERVE_SCORE", case["case"], flush=True)
        return

    arrays = [np.memmap(snap["calib"]["path"], dtype=np.float32, mode="r") for snap in candidates]
    fits = ProgressFits(np.stack(arrays), [snap["id"] for snap in candidates], folder / "fits")
    ages = [snap["age"] for snap in candidates]
    results, audits, choices = [], {}, {}
    for inference in plan["inference_budgets"]:
        cap = min(len(candidates), inference // config["decode_flops"])
        assert cap >= 1
        if cap not in choices:
            choices[cap] = paper(fits, ages, cap, converged=True)
        choice = choices[cap]
        weights_by_index = [(i, w) for i, w in zip(choice["subset"], choice["weights"], strict=True) if w > 0]
        subset, weights = (tuple(items) for items in zip(*weights_by_index, strict=True))
        assert 0 < len(subset) <= cap and abs(sum(weights) - 1) < 1e-10
        key = subset, weights
        if key not in audits:
            audits[key] = {split: mixture_audit(candidates, subset, weights, split) for split in ("calib", "val")}
        audit = audits[key]
        assert abs(audit["calib"]["nll"] - choice["loss"]) < 1e-9
        results.append(dict(case=case["case"], depth=config["depth"], N=config["N"], M=config["M"],
                            target_prefix_flops=config["target_prefix_flops"],
                            prefix_flops=config["prefix_flops"], prefix_epochs=config["prefix_epochs"],
                            train_flops=total_flops, inference_budget=inference,
                            inference_flops=len(subset) * config["decode_flops"], k=len(subset),
                            kmax=cap, candidates=len(candidates), strategy=choice["strategy"],
                            first_two_cycle_k1_nll=two_cycle_nll[0] if config["M"] == 1 else None,
                            validation_nll=audit["val"]["nll"], calibration_nll=audit["calib"]["nll"],
                            members=[dict(id=candidates[i]["id"], epoch=candidates[i]["epoch"], weight=w)
                                     for i, w in weights_by_index], audit=audit))
        print("SCORE", case["case"], inference, len(subset), audit["val"]["nll"], flush=True)
    atomic_json(destination, dict(manifest=manifest, scores=results))
    print("COMPLETE_SCORE", case["case"], len(results), flush=True)


def report():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plan = read_json(PLAN)
    scores = [row for case in plan["cases"] for row in
              read_json(OUT / "scoring" / case["case"] / "scores.json")["scores"]]
    assert len(scores) == 85
    counts = np.array(scores[0]["audit"]["val"]["block_counts"])
    draws = np.random.default_rng(0).integers(0, len(counts), size=(2000, len(counts)))
    comparisons, selections, minimums = [], [], []
    for inference in plan["inference_budgets"]:
        eligible = [row for row in scores if row["inference_budget"] == inference]
        paper_m1, paper_m2 = (next(row for row in eligible if row["case"] == f"paper-m{m}") for m in (1, 2))
        swept = [row for row in eligible if row["target_prefix_flops"] is not None]
        assert len(swept) == 15
        for row in swept:
            comparisons.append(dict(case=row["case"], depth=row["depth"], prefix_flops=row["prefix_flops"],
                                    inference_budget=inference, validation_nll=row["validation_nll"],
                                    paper_m1_nll=paper_m1["validation_nll"], paper_m2_nll=paper_m2["validation_nll"],
                                    **{f"vs_m{m}_{key}": value for m, ref in ((1, paper_m1), (2, paper_m2))
                                       for key, value in compare(row, ref, draws, counts).items()}))
        for label, subset in [*( (f"d{d}", [s for s in swept if s["depth"] == d]) for d in DEPTHS), ("all", swept)]:
            selected = min(subset, key=lambda row: row["calibration_nll"])
            observed = min(subset, key=lambda row: row["validation_nll"])
            for dest, row in ((selections, selected), (minimums, observed)):
                dest.append(dict(group=label, inference_budget=inference, case=row["case"],
                                 depth=row["depth"], prefix_flops=row["prefix_flops"], k=row["k"],
                                 validation_nll=row["validation_nll"],
                                 paper_m1_nll=paper_m1["validation_nll"], paper_m2_nll=paper_m2["validation_nll"]))
    compact = [{k: v for k, v in row.items() if k not in ("audit", "members")} for row in scores]
    write_csv(OUT / "scores.csv", compact)
    write_csv(OUT / "comparison.csv", comparisons)
    write_csv(OUT / "calibration_selected.csv", selections)
    write_csv(OUT / "validation_minima.csv", minimums)
    atomic_json(OUT / "summary.json", dict(calibration_selected=selections, validation_minima=minimums,
                baselines=[r for r in compact if r["target_prefix_flops"] is None],
                inference_budgets=plan["inference_budgets"], comparison_points=len(comparisons)))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for label, color in (("all", "#9b4825"), ("d8", "#6a78a4"), ("d9", "#366e74"), ("d10", "#7d653f")):
        chosen = [row for row in selections if row["group"] == label]
        ax.plot([row["inference_budget"] / 1e9 for row in chosen], [row["validation_nll"] for row in chosen],
                marker="o", label="Sweep, calibration-selected" if label == "all" else label,
                color=color, alpha=1 if label == "all" else .55)
    for m, color in ((1, "#157b4f"), (2, "#174e83")):
        ref = [row for row in scores if row["case"] == f"paper-m{m}"]
        ax.plot([row["inference_budget"] / 1e9 for row in ref], [row["validation_nll"] for row in ref],
                marker="s", label=f"Paper M={m}", color=color, linestyle="--")
    ticks = [value / 1e9 for value in plan["inference_budgets"]]
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, labels=[f"{x:g}" for x in ticks])
    ax.set(xlabel="Inference budget (GFLOPs/token)", ylabel="Validation NLL")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False, ncols=2)
    fig.savefig(OUT / "comparison.png", dpi=180)
    plt.close(fig)
    print("COMPLETE_REPORT", len(scores), "scores and", len(comparisons), "sweep comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("score").add_argument("index", type=int, choices=range(17))
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "score":
        score(args.index)
    else:
        report()
