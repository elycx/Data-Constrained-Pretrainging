"""Compare a re-accounted pair of seed-0 suffixes with the existing ensembles."""
import argparse
from pathlib import Path

from cim_common import atomic_json, digest, targets_at
from cycle_budget_d9_m import OUT as EXPERIMENT, PLAN as TRAINING_PLAN, candidates_for, read_json, write_csv

OUT = EXPERIMENT / "shared_prefix_proxy"
PLAN = OUT / "plan.json"
BASELINES = EXPERIMENT / "weighted_greedy"


def freeze_plan():
    source = read_json(TRAINING_PLAN)
    long, short = (case["trajectories"][0] for case in source["cases"])
    a, b = long["spec"], short["spec"]
    for key in ("depth", "N", "U", "seed", "prefix_rows", "prefix_flops", "row_flops", "transfer_epochs",
                "lr_multiplier", "wd", "warmup_updates", "decode_flops"):
        assert a[key] == b[key], key
    start, row_flops = a["prefix_rows"], a["row_flops"]
    long_end, short_end = a["cycle_ends"][-1], b["cycle_ends"][-1]
    kept_end = long_end - (short_end - start)
    branches = []
    for arm, item, end in (("long", long, kept_end), ("short", short, short_end)):
        spec = item["spec"]
        path = Path(item["archived_manifest"]) if "archived_manifest" in item else EXPERIMENT / item["label"] / "complete.json"
        run = read_json(path)
        assert run["identity"]["spec"] == spec and run["identity"]["data"] == source["data"]
        kept = [s for s in run["snapshots"] if start < s["row"] <= end]
        branches.append(dict(arm=arm, label=item["label"], cutoff_row=end, cutoff_epoch=targets_at(end) / spec["U"],
                             cycle_flops=(end - start) * row_flops, snapshots=len(kept),
                             last_snapshot_epoch=kept[-1]["epoch"], manifest_sha256=digest(path)))
    total = start * row_flops + sum(arm["cycle_flops"] for arm in branches)
    assert total == a["actual_train_flops"] == 2 * b["actual_train_flops"]
    for m in (1, 2):
        assert all(r["train_flops"] == total
                   for r in read_json(BASELINES / f"m{m}/scores.json")["scores"])
    plan = dict(training_plan_sha256=digest(TRAINING_PLAN), branches=branches,
                virtual_train_flops=total, prefix_flops=start * row_flops,
                decode_flops=a["decode_flops"], inference_budgets=source["inference_budgets"],
                baseline_sha256={str(m):digest(BASELINES / f"m{m}/scores.json") for m in (1, 2)},
                prefix="Independently computed with the same seed and recipe. Count it once for this proxy.")
    if PLAN.exists():
        assert read_json(PLAN) == plan
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_json(PLAN, plan)
    for b in branches:
        print(b["arm"], b["cycle_flops"], b["snapshots"], b["last_snapshot_epoch"], flush=True)
    print("ACCOUNTED_TRAIN_FLOPS", total, flush=True)


def score():
    import numpy as np

    from cim_fine.cim_select import SOLVER, greedy
    from cim_select import mixture_audit
    from cycle_start_transfer_score import ProgressFits

    plan = read_json(PLAN)
    source = read_json(TRAINING_PLAN)
    assert digest(TRAINING_PLAN) == plan["training_plan_sha256"]
    case = dict(trajectories=[case["trajectories"][0] for case in source["cases"]])
    all_candidates, hashes, _ = candidates_for(case, source)
    assert hashes == [b["manifest_sha256"] for b in plan["branches"]]
    candidates = []
    for b in plan["branches"]:
        kept = [dict(s, branch=b["arm"]) for s in all_candidates
                if s["id"].startswith(b["label"] + ":") and s["row"] <= b["cutoff_row"]]
        assert len(kept) == b["snapshots"] and kept[-1]["epoch"] == b["last_snapshot_epoch"]
        candidates.extend(kept)
    manifest = dict(plan_sha256=digest(PLAN), source_sha256=digest(Path(__file__)), solver=SOLVER)
    target = OUT / "scores.json"
    if target.exists():
        assert read_json(target)["manifest"] == manifest
        print("PRESERVE_SCORE", flush=True)
        return
    caps = {I: min(len(candidates), I // plan["decode_flops"]) for I in plan["inference_budgets"]}
    arrays = [np.memmap(s["calib"]["path"], dtype=np.float32, mode="r") for s in candidates]
    fits = ProgressFits(np.stack(arrays), [s["id"] for s in candidates], OUT / "fits")
    path, trace = greedy(fits, max(caps.values()))
    atomic_json(OUT / "greedy_path.json", dict(manifest=manifest, path=path, trace=trace))
    rows = []
    for I, cap in caps.items():
        chosen = min(path[:cap], key=lambda item: item["loss"])
        members = [(i, w) for i, w in zip(chosen["subset"], chosen["weights"], strict=True) if w > 0]
        subset, weights = zip(*members, strict=True)
        assert 0 < len(subset) <= cap and abs(sum(weights) - 1) < 1e-10
        audit = {split: mixture_audit(candidates, subset, weights, split) for split in ("calib", "val")}
        assert abs(audit["calib"]["nll"] - chosen["loss"]) < 1e-9
        rows.append(dict(inference_budget=I, k=len(subset), train_flops=plan["virtual_train_flops"],
                         actual_inference_flops=len(subset) * plan["decode_flops"], candidates=len(candidates),
                         validation_nll=audit["val"]["nll"], calibration_nll=audit["calib"]["nll"], audit=audit,
                         members=[dict(id=candidates[i]["id"], branch=candidates[i]["branch"],
                                       epoch=candidates[i]["epoch"], weight=w) for i, w in members]))
        print("SCORE", I, len(subset), audit["val"]["nll"], flush=True)
    atomic_json(target, dict(manifest=manifest, scores=rows))
    print("COMPLETE_SCORE", len(candidates), len(rows), flush=True)


def report():
    import matplotlib
    import numpy as np

    from cycle_start_transfer_score import compare

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plan = read_json(PLAN)
    results = read_json(OUT / "scores.json")["scores"]
    bases = []
    for m in (1, 2):
        path = BASELINES / f"m{m}/scores.json"
        assert digest(path) == plan["baseline_sha256"][str(m)]
        bases.append(read_json(path)["scores"])
    counts = np.array(results[0]["audit"]["val"]["block_counts"])
    draws = np.random.default_rng(0).integers(0, len(counts), size=(2000, len(counts)))
    rows = []
    for proxy, one, two in zip(results, *bases, strict=True):
        I = proxy["inference_budget"]
        assert all(r["inference_budget"] == I and r["train_flops"] == proxy["train_flops"] for r in (one, two))
        members = proxy["members"]
        rows.append(dict(inference_budget=I, train_flops=proxy["train_flops"],
                         proxy_k=proxy["k"], m1_k=one["k"], m2_k=two["k"],
                         proxy_validation_nll=proxy["validation_nll"],
                         m1_validation_nll=one["validation_nll"], m2_validation_nll=two["validation_nll"],
                         long_k=sum(x["branch"]=="long" for x in members),
                         short_k=sum(x["branch"]=="short" for x in members),
                         long_weight=sum(x["weight"] for x in members if x["branch"]=="long"),
                         short_weight=sum(x["weight"] for x in members if x["branch"]=="short"),
                         **{f"vs_m{m}_{key}":value for m, ref in ((1, one), (2, two))
                            for key, value in compare(proxy, ref, draws, counts).items()}))
    write_csv(OUT / "comparison.csv", rows)
    atomic_json(OUT / "summary.json", dict(comparisons=rows, compute=plan, bootstrap="Paired validation blocks"))
    x = [r["inference_budget"] / 1e9 for r in rows]
    fig, ax = plt.subplots(figsize=(7.7, 4.5), layout="constrained")
    for name, label, color in (("m1", "M=1", "#185b81"), ("m2", "M=2 independent", "#a5472c"),
                               ("proxy", "Shared-prefix proxy", "#267059")):
        ax.plot(x, [r[f"{name}_validation_nll"] for r in rows], marker="o", color=color, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(x, labels=[f"{v:g}" for v in x])
    ax.set(xlabel="Inference budget (GFLOPs/token)", ylabel="Validation NLL")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    fig.savefig(OUT / "comparison.png", dpi=180)
    plt.close(fig)
    print("COMPLETE_REPORT", len(rows), "comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("plan", "score", "report"))
    command = parser.parse_args().command
    if command == "plan":
        freeze_plan()
    elif command == "score":
        score()
    else:
        report()
