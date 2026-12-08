"""Compare new schedules against the matched one-epoch cycle experiments."""
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np

import report as audit
from cim_common import atomic_json, digest
from cim_select import mixture_audit
from recipe import ENDS, RECIPE
from variants import OUT, SPECS, SWEEP

MILESTONES = (1, 8, 16, 24, 32, len(ENDS))
BASELINE = "original"
GRID = SWEEP / "cycle_schedule_explore"
REFINE = OUT / "floor_refine"
HISTORICAL = {
    BASELINE: (SWEEP, "Original linear decay"),
    "peak_1p2": (SWEEP, "Peak 1.20×"),
    "peak_1p4": (SWEEP, "Peak 1.40×"),
    "first1_then1p2": (SWEEP / "first1_then1p2", "Peak 1.00× for one cycle, then 1.20×"),
    "half1_then1p2": (SWEEP / "half1_then1p2", "Peak 1.00× for half the cycles, then 1.20×"),
}


def historical_scores(directory, phase):
    with (directory / "ensemble_nll_by_k.csv").open() as handle:
        return [dict(k=int(row["k"]), actual_k=int(row["actual_k"]),
                     calibration_nll=float(row["calibration_nll"]),
                     validation_nll=float(row["validation_nll"]))
                for row in csv.DictReader(handle) if row["phase"] == phase]


def add_arm(scores, phase, folder, group, label, rows, common):
    complete = audit.load_json(folder / "complete.json")
    assert complete["identity"]["common"] == common, phase
    assert [snap["row"] for snap in complete["snapshots"]] == ENDS, phase
    assert complete["step"] == RECIPE["updates"] and complete["rows"] == RECIPE["rows"], phase
    fit = audit.load_json(folder / "weighted_greedy.json")
    assert fit["manifest"]["training_sha256"] == digest(folder / "complete.json"), phase
    assert [row["k"] for row in rows] == list(range(1, len(ENDS) + 1)), phase
    for k, (row, model) in enumerate(zip(rows, fit["path"], strict=True), 1):
        weights, subset = model["weights"], model["subset"]
        assert len(weights) == len(set(subset)) == k, (phase, k)
        assert sum(weight > 0 for weight in weights) == row["actual_k"], (phase, k)
        assert math.isclose(model["loss"], row["calibration_nll"], abs_tol=1e-9, rel_tol=0.)
        assert model["gap"] <= model["solver"]["gap_tol"]
        weighted = sum(complete["snapshots"][i]["val"]["nll"] * w
                       for i, w in zip(subset, weights, strict=True))
        row.update(phase=phase, group=group, schedule=label, effective_k=1. / sum(w*w for w in weights),
                   weighted_single_validation_nll=weighted,
                   validation_jensen_gain=weighted - row["validation_nll"])
    scores[phase] = [dict(phase=r["phase"], group=r["group"], schedule=r["schedule"], k=r["k"],
                          actual_k=r["actual_k"], effective_k=r["effective_k"],
                          calibration_nll=r["calibration_nll"], validation_nll=r["validation_nll"],
                          weighted_single_validation_nll=r["weighted_single_validation_nll"],
                          validation_jensen_gain=r["validation_jensen_gain"]) for r in rows]
    return dict(folder=str(folder), complete_sha256=digest(folder / "complete.json"),
                fit_sha256=digest(folder / "weighted_greedy.json"),
                final_single_validation_nll=complete["snapshots"][-1]["val"]["nll"])


def blocks(folder, k):
    complete = audit.load_json(folder / "complete.json")
    fit = audit.load_json(folder / "weighted_greedy.json")["path"][k-1]
    stats = mixture_audit(complete["snapshots"], fit["subset"], fit["weights"])
    return np.array(stats["block_counts"]), np.array(stats["block_sums"]), max(stats["block_counts"])


def paired(candidates, scores, sources):
    output = []
    for k in (32, len(ENDS)):
        counts, base, block_length = blocks(Path(sources[BASELINE]["folder"]), k)
        rng = np.random.default_rng(20261203 + k)
        draws = rng.integers(0, len(counts), size=(5000, len(counts)))
        denominator = counts[draws].sum(axis=1)
        for phase in candidates:
            weights, sums, _ = blocks(Path(sources[phase]["folder"]), k)
            np.testing.assert_array_equal(counts, weights)
            delta = sums - base
            estimate = float(delta.sum() / counts.sum())
            assert abs(estimate - scores[phase][k-1]["delta_vs_original"]) < 1e-9
            distribution = delta[draws].sum(axis=1) / denominator
            output.append(dict(phase=phase, k=k, delta_vs_original=estimate, block_tokens=block_length,
                               interval_95=np.quantile(distribution, [.025, .975]).tolist()))
    return output


def plot(scores, ranking, calibration_winner):
    leaders = list(dict.fromkeys([BASELINE, calibration_winner, *ranking[:3]]))
    new_leaders = [p for p in ranking if scores[p][0]["group"] in ("followup", "floor_refine")][:4]
    selected = list(dict.fromkeys([*leaders, *new_leaders]))
    colors = dict(zip(selected, plt.get_cmap("tab10").colors))
    fig, (curves, bars) = plt.subplots(1, 2, figsize=(14, 7.7), layout="constrained",
                                      gridspec_kw={"width_ratios": [1.2, 1.]})
    for phase in selected:
        values = scores[phase][7:]
        curves.plot([r["k"] for r in values], [1000*r["delta_vs_original"] for r in values],
                    label=values[0]["schedule"], color=colors[phase], lw=1.6,
                    alpha=1. if phase in leaders else .65)
    curves.set(xlim=(8, len(ENDS)), xticks=MILESTONES[1:], xlabel="Snapshot budget k",
               ylabel="Validation NLL change vs. original (millinats)")
    curves.legend(loc="best", frameon=False, fontsize=8)
    labels = [scores[p][0]["schedule"] for p in ranking]
    deltas = [1000*scores[p][-1]["delta_vs_original"] for p in ranking]
    shades = ["#296376" if scores[p][0]["group"] in ("followup", "floor_refine")
              else "#b1b6bd" for p in ranking]
    bars.barh(labels, deltas, color=shades, height=.7)
    bars.invert_yaxis()
    bars.axvline(0., color="#333333", lw=1)
    bars.set(xlabel=f"Validation NLL change at k={len(ENDS)} (millinats)")
    bars.tick_params(axis="y", labelsize=8)
    bars.legend(handles=[Patch(color="#296376", label="New runs"),
                         Patch(color="#b1b6bd", label="Prior runs")],
                loc="upper right", frameon=False, fontsize=8)
    audit.style(curves)
    bars.set_axisbelow(True)
    bars.grid(axis="x", color="#e3e6e8")
    bars.spines[["top", "right"]].set_visible(False)
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"large_k_comparison.{extension}", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    common = audit.load_json(SWEEP / "prefix/complete.json")["identity"]["common"]
    scores, sources = {}, {}
    for phase, (directory, label) in HISTORICAL.items():
        folder = directory if phase == directory.name else directory / phase
        sources[phase] = add_arm(scores, phase, folder, "historical", label,
                                 historical_scores(directory, phase), common)
    for directory, specs, group in ((GRID, audit.load_json(GRID / "variants.json"), "existing_grid"),
                                    (OUT, SPECS, "followup"),
                                    (REFINE, audit.load_json(REFINE / "variants.json"), "floor_refine")):
        for phase, spec in specs.items():
            folder = directory / phase
            scored = audit.load_json(folder / "ensemble_scores.json")
            assert scored["manifest"]["training_sha256"] == digest(folder / "complete.json")
            sources[phase] = add_arm(scores, phase, folder, group, spec["label"], scored["scores"], common)
    for rows in scores.values():
        for row, ref in zip(rows, scores[BASELINE], strict=True):
            row["delta_vs_original"] = row["validation_nll"] - ref["validation_nll"]
    ranking = sorted(scores, key=lambda p: scores[p][-1]["validation_nll"])
    calibration = sorted(scores, key=lambda p: scores[p][-1]["calibration_nll"])
    # These data-block intervals describe held-out sampling variability at fixed weights.
    new_winner = next(p for p in ranking if scores[p][0]["group"] in ("followup", "floor_refine"))
    best_alternative = next(p for p in ranking if p != BASELINE)
    selected = tuple(p for p in dict.fromkeys((calibration[0], best_alternative, new_winner)) if p != BASELINE)
    intervals = paired(selected, scores, sources)
    table = [row for phase in ranking for row in scores[phase]]
    audit.write_csv(OUT / "ensemble_nll_by_k.csv", table)
    audit.write_csv(OUT / "large_k_summary.csv", [row for row in table if row["k"] in MILESTONES])
    plot(scores, ranking, calibration[0])
    atomic_json(OUT / "comparison.json", dict(recipe=RECIPE, sources=sources, validation_ranking=ranking,
                calibration_ranking=calibration, paired_intervals=intervals, scores=scores))
    for phase in ranking:
        print(phase, [round(scores[phase][k-1]["validation_nll"], 8) for k in MILESTONES], flush=True)
    print("COMPLETE_FOLLOWUP_REPORT", OUT, flush=True)


if __name__ == "__main__":
    main()
