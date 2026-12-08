"""Score all complete-cycle snapshots with jointly weighted forward selection."""
import argparse
from pathlib import Path

from cim_common import atomic_json, digest
from cycle_budget_d9_m import OUT as EXPERIMENT, PLAN, candidates_for, read_json, write_csv

OUT = EXPERIMENT / "weighted_greedy"


def score(m):
    import numpy as np

    from cim_fine.cim_select import SOLVER, greedy
    from cim_select import mixture_audit
    from cycle_start_transfer_score import ProgressFits

    plan = read_json(PLAN)
    case = plan["cases"][m - 1]
    assert case["M"] == len(case["trajectories"]) == m
    spec = case["trajectories"][0]["spec"]
    candidates, training_hashes, cost = candidates_for(case, plan)
    assert len(candidates) == sum(t["spec"]["complete_cycles"] for t in case["trajectories"])
    folder = OUT / f"m{m}"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / "scores.json"
    manifest = dict(training_sha256=training_hashes, plan_sha256=digest(PLAN), solver=SOLVER,
                    source_sha256=digest(Path(__file__)))
    if destination.exists():
        assert read_json(destination)["manifest"] == manifest
        print("PRESERVE_SCORE", m, flush=True)
        return
    caps = {budget: min(len(candidates), budget // spec["decode_flops"])
            for budget in plan["inference_budgets"]}
    arrays = [np.memmap(s["calib"]["path"], dtype=np.float32, mode="r") for s in candidates]
    fits = ProgressFits(np.stack(arrays), [s["id"] for s in candidates], folder / "fits")
    path, trace = greedy(fits, max(caps.values()))
    atomic_json(folder / "greedy_path.json", dict(manifest=manifest, path=path, trace=trace))

    rows = []
    audits = {}
    for inference, cap in caps.items():
        chosen = min(path[:cap], key=lambda item: item["loss"])
        members = [(i, w) for i, w in zip(chosen["subset"], chosen["weights"], strict=True) if w > 0]
        subset, weights = zip(*members, strict=True)
        assert abs(sum(weights) - 1.) < 1e-10 and 0 < len(subset) <= cap
        key = subset, weights
        if key not in audits:
            audits[key] = {split: mixture_audit(candidates, subset, weights, split) for split in ("calib", "val")}
        audit = audits[key]
        assert abs(audit["calib"]["nll"] - chosen["loss"]) < 1e-9
        rows.append(dict(M=m, inference_budget=inference, actual_inference_flops=len(subset) * spec["decode_flops"],
                         k=len(subset), kmax=cap, candidates=len(candidates), train_flops=cost,
                         validation_nll=audit["val"]["nll"], calibration_nll=audit["calib"]["nll"], audit=audit,
                         members=[dict(id=candidates[i]["id"], seed=candidates[i]["seed"],
                                       epoch=candidates[i]["epoch"], weight=w) for i, w in members]))
        print("SCORE", m, inference, len(subset), audit["val"]["nll"], flush=True)
    atomic_json(destination, dict(manifest=manifest, scores=rows))
    print("COMPLETE_SCORE", m, len(candidates), len(rows), flush=True)


def report():
    import matplotlib
    import numpy as np

    from cycle_start_transfer_score import compare

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plan = read_json(PLAN)
    one, two = [read_json(OUT / f"m{m}/scores.json")["scores"] for m in (1, 2)]
    assert [r["inference_budget"] for r in one] == plan["inference_budgets"]
    counts = np.array(one[0]["audit"]["val"]["block_counts"])
    draws = np.random.default_rng(0).integers(0, len(counts), size=(2000, len(counts)))
    rows = []
    for a, b in zip(one, two, strict=True):
        assert a["train_flops"] == b["train_flops"] and a["inference_budget"] == b["inference_budget"]
        rows.append(dict(inference_budget=a["inference_budget"], train_flops=a["train_flops"],
                         m1_k=a["k"], m2_k=b["k"], m1_candidates=a["candidates"], m2_candidates=b["candidates"],
                         m1_inference_flops=a["actual_inference_flops"], m2_inference_flops=b["actual_inference_flops"],
                         m1_validation_nll=a["validation_nll"], m2_validation_nll=b["validation_nll"],
                         m2_seed0_weight=sum(s["weight"] for s in b["members"] if s["seed"] == 0),
                         m2_seed1_weight=sum(s["weight"] for s in b["members"] if s["seed"] == 1),
                         **compare(b, a, draws, counts)))
    write_csv(OUT / "comparison.csv", rows)
    atomic_json(OUT / "summary.json", dict(comparisons=rows, selection="Weighted forward greedy on calibration",
                bootstrap="Paired validation blocks conditional on the trained seeds and calibration fits."))
    x = [r["inference_budget"] / 1e9 for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    for m, color in ((1, "#185b81"), (2, "#a5472c")):
        ax.plot(x, [r[f"m{m}_validation_nll"] for r in rows], marker="o", color=color, label=f"M={m}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, labels=[f"{v:g}" for v in x])
    ax.set(title="Weighted greedy snapshot ensembles", xlabel="Inference budget (GFLOPs/token)",
           ylabel="Validation NLL")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    fig.savefig(OUT / "comparison.png", dpi=180)
    plt.close(fig)
    print("COMPLETE_REPORT", len(rows), "comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("score").add_argument("m", type=int, choices=(1, 2))
    commands.add_parser("report")
    args = parser.parse_args()
    if args.command == "score":
        score(args.m)
    else:
        report()
