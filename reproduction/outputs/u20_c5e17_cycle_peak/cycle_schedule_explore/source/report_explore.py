"""Compare all schedule arms, with large-k ranking and paired validation offsets."""
import csv
import math

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

import report as audit
from cim_common import atomic_json, digest
from cim_select import mixture_audit
from recipe import ENDS, PREFIX_STEPS, RECIPE
from variants import OUT, PHASES, SPECS, SWEEP

BASELINE = "original"
ALL = (BASELINE, *PHASES)
BIG_K = (16, 32, 37)
LABELS = {BASELINE: "Original linear decay", **{p: s["label"] for p, s in SPECS.items()}}
COLORS = dict(zip(ALL, ("#1b2836", *plt.get_cmap("tab10").colors[:9]), strict=True))


def source(phase):
    return (SWEEP if phase == BASELINE else OUT) / phase


def read_scores(phase):
    if phase != BASELINE:
        folder = source(phase)
        scored = audit.load_json(folder / "ensemble_scores.json")
        assert scored["manifest"]["training_sha256"] == digest(folder / "complete.json")
        return scored["scores"]
    with (SWEEP / "ensemble_nll_by_k.csv").open() as file:
        rows = [r for r in csv.DictReader(file) if r["phase"] == BASELINE]
    return [dict(phase=phase, cycle_peak=1., k=int(r["k"]), actual_k=int(r["actual_k"]),
                 calibration_nll=float(r["calibration_nll"]), validation_nll=float(r["validation_nll"]),
                 best_single_snapshot_epoch=float(r["best_single_snapshot_epoch"]),
                 gain_from_k1=float(r["gain_from_k1"])) for r in rows]


def decompose(phase, snapshots, scores):
    fit = audit.load_json(source(phase) / "weighted_greedy.json")["path"]
    assert len(fit) == len(scores) == len(ENDS)
    results = []
    for k, (row, values) in enumerate(zip(fit, scores, strict=True), 1):
        idx, weights = row["subset"], row["weights"]
        assert row["gap"] <= row["solver"]["gap_tol"]
        assert len(idx) == k == values["k"] and len(set(idx)) == k
        assert math.isclose(sum(weights), 1., abs_tol=1e-12, rel_tol=0.)
        weighted_single = sum(w * snapshots[i]["val"]["nll"] for i,w in zip(idx,weights,strict=True))
        results.append(dict(**values,
                            validation_weighted_mean_single_nll=weighted_single,
                            validation_jensen_gain=weighted_single-values["validation_nll"],
                            effective_k=1./sum(w*w for w in weights)))
    return results


def blocks(phase, k):
    folder = source(phase)
    snapshots = audit.load_json(folder / "complete.json")["snapshots"]
    weights = audit.load_json(folder / "weighted_greedy.json")["path"][k-1]
    return mixture_audit(snapshots, weights["subset"], weights["weights"])


def paired_intervals(phases, scores):
    comparisons = []
    for k in BIG_K:
        baseline = blocks(BASELINE, k)
        counts = np.array(baseline["block_counts"])
        rng = np.random.default_rng(k)
        draws = rng.integers(0, len(counts), size=(5000, len(counts)))
        denominator = counts[draws].sum(axis=1)
        for phase in phases:
            trial = blocks(phase, k)
            assert trial["block_counts"] == baseline["block_counts"]
            delta = np.array(trial["block_sums"]) - np.array(baseline["block_sums"])
            estimate = float(delta.sum() / counts.sum())
            expected = scores[phase][k-1]["validation_nll"] - scores[BASELINE][k-1]["validation_nll"]
            assert abs(estimate - expected) < 1e-9
            dist = delta[draws].sum(axis=1) / denominator
            comparisons.append(dict(phase=phase, k=k, delta=estimate,
                                    percentile_95=np.quantile(dist, (.025,.975)).tolist()))
    return comparisons


def plot_ensemble(scores, ordered):
    fig, (curves, bars) = plt.subplots(1, 2, figsize=(13.4, 5.5), layout="constrained",
                                       gridspec_kw={"width_ratios": [1.3, 1]})
    fig.suptitle("Cycle schedule sweep · validation NLL by snapshot budget",
                 x=.07, ha="left", fontsize=16, weight="bold")
    for p in ALL:
        path = scores[p]
        curves.plot([v["k"] for v in path], [v["validation_nll"] for v in path],
                    color=COLORS[p], lw=2.7 if p == BASELINE else 1.5, label=LABELS[p])
    curves.set(xlabel="Snapshot budget k", ylabel="Validation NLL (nats)",
               xticks=(1, 4, 8, 16, 24, 32, 37))
    curves.legend(loc="upper right", frameon=False, fontsize=8, ncol=2)
    ref = scores[BASELINE][-1]["validation_nll"]
    d = [scores[p][-1]["validation_nll"] - ref for p in ordered]
    bars.barh([LABELS[p] for p in ordered], d, color=[COLORS[p] for p in ordered], height=.61)
    bars.axvline(0, lw=1., color="#555b64")
    bars.invert_yaxis()
    bars.set(xlabel="Δ at k=37 vs original (nats)", title="Largest snapshot budget")
    for a in (curves, bars):
        audit.style(a)
    bars.grid(False, axis="y")
    bars.grid(axis="x", color="#d9dfe5", alpha=.75)
    fig.savefig(OUT / "ensemble_nll_by_k.png", dpi=170, facecolor="white")
    plt.close(fig)


def plot_learning_curves(curves, ranked):
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.1), layout="constrained")
    fig.suptitle("Learning curves of the leading large-k schedules",
                 x=.07, ha="left", fontsize=16, weight="bold")
    for row, (key, label) in enumerate((("training_nll", "Training NLL (nats)"),
                                        ("validation_nll", "Validation NLL (nats)"))):
        for col, axis in enumerate(axes[row]):
            start = RECIPE["prefix_epochs"]
            audit.style(axis)
            axis.axvline(start, color="#848b94", lw=1., ls="--")
            prefix = [r for r in curves[BASELINE] if r["update"] <= PREFIX_STEPS and r[key] is not None]
            axis.plot([r["epoch"] for r in prefix], [r[key] for r in prefix],
                      color="#75818d", lw=2., label="Shared pre-cycle training")
            arms = (BASELINE, *ranked)
            for p in arms:
                path = [prefix[-1], *(r for r in curves[p] if r["update"] > PREFIX_STEPS)]
                axis.plot([r["epoch"] for r in path], [r[key] for r in path], color=COLORS[p],
                          lw=2.3 if p == BASELINE else 1.5, label=LABELS[p])
            axis.set_ylabel(label)
            if row == 1:
                axis.set_xlabel("Training progress (epochs)")
            if col == 0:
                axis.set_xlim(-.4, RECIPE["R"]+1.)
            else:
                values = [r[key] for p in arms for r in curves[p] if r["epoch"] >= start - 1]
                pad = max(.01, .08*(max(values)-min(values)))
                axis.set(xlim=(start-1., RECIPE["R"]+.5), ylim=(min(values)-pad,max(values)+pad))
    axes[0, 0].set_title("Full trajectory", loc="left", fontsize=11)
    axes[0, 1].set_title("Cycle phase detail", loc="left", fontsize=11)
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=9)
    fig.savefig(OUT / "training_validation_curves.png", dpi=170, facecolor="white")
    plt.close(fig)


def report():
    prefix = audit.load_json(SWEEP / "prefix/complete.json")
    prefix_steps = audit.read_steps(SWEEP / "prefix", 1, PREFIX_STEPS)
    scores, curves, final = {}, {}, {}
    for p in ALL:
        folder = source(p)
        data = audit.load_json(folder / "complete.json")
        assert data["identity"]["common"] == prefix["identity"]["common"]
        snapshots = data["snapshots"]
        assert [s["row"] for s in snapshots] == ENDS
        scores[p] = decompose(p, snapshots, read_scores(p))
        post_steps = audit.read_steps(folder, PREFIX_STEPS+1, RECIPE["updates"])
        curves[p] = audit.epoch_curves(prefix_steps, prefix["snapshots"], p, post_steps, snapshots)
        final[p] = snapshots[-1]["val"]["nll"]

    order = sorted(ALL, key=lambda p: scores[p][-1]["validation_nll"])
    cal = sorted(ALL, key=lambda p: scores[p][-1]["calibration_nll"])
    new_candidates = [p for p in order if p != BASELINE]
    interval_arms = list(dict.fromkeys((new_candidates[0], next(p for p in cal if p!=BASELINE))))
    audit.write_csv(OUT / "ensemble_nll_by_k.csv", [r for p in ALL for r in scores[p]])
    audit.write_csv(OUT / "learning_curves.csv", [r for p in ALL for r in curves[p]])
    plot_ensemble(scores, order)
    plot_learning_curves(curves, new_candidates[:3])
    intervals = paired_intervals(interval_arms, scores)
    atomic_json(OUT / "comparison.json",
                dict(recipe=RECIPE, schedules=SPECS, rank_k37_validation=order,
                     rank_k37_calibration=cal, final_single_validation_nll=final,
                     paired_validation_block_intervals=intervals, ensemble_scores=scores))
    for p in order:
        print(p, [round(scores[p][k-1]["validation_nll"],8) for k in BIG_K], flush=True)
    print("COMPLETE_REPORT", OUT, flush=True)


if __name__ == "__main__":
    names = {BASELINE: 1., **{p: s.get("peak",1.) for p,s in SPECS.items()}}
    audit.PEAKS = names
    report()
