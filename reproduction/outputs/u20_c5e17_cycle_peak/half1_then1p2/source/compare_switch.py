"""Fit and compare the halfway peak increase against the existing sweep."""
import math

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

import fit as fitting
import report as audit
from cim_common import U, atomic_json, targets_at
from recipe import BATCHES, ENDS, HALF, OUT, PREFIX_STEPS, RECIPE, learning_rates

from switch_spec import EARLY_CYCLES, EARLY_PEAK, LATE_PEAK, PHASE, SWITCH_ROW, SWITCH_UPDATE, peak_at

DEST = OUT / PHASE
PREVIOUS_SWITCH = "first1_then1p2"
SWITCH_EPOCH = targets_at(SWITCH_ROW) / U
VARIANTS = ("original", "peak_1p2", PREVIOUS_SWITCH, PHASE)
COLORS = {"original": "#2166a5", "peak_1p2": "#d07624", PREVIOUS_SWITCH: "#77717f",
          PHASE: "#168173"}
LABELS = {"original": "Original peak", "peak_1p2": "1.2× from cycle 1",
          PREVIOUS_SWITCH: "1.2× from cycle 2", PHASE: "1.2× from cycle 19"}
STYLES = {PREVIOUS_SWITCH: "--"}


def compare():
    # Reuse the calibrated fitter and existing all-k audit. The old recipe and
    # saved baselines keep their original identities.
    new_peaks = {**audit.PEAKS, PREVIOUS_SWITCH: 1.2, PHASE: LATE_PEAK}
    fitting.PEAKS = new_peaks
    audit.PEAKS = new_peaks
    trial = audit.load_json(DEST / "complete.json")
    prefix = audit.load_json(OUT / "prefix/complete.json")
    base = audit.load_json(OUT / "original/complete.json")
    assert trial["identity"]["common"] == prefix["identity"]["common"] == base["identity"]["common"]
    assert trial["step"] == RECIPE["updates"] and trial["rows"] == RECIPE["rows"]
    assert trial["identity"]["early_cycle_peak"] == EARLY_PEAK
    assert trial["identity"]["cycle_peak"] == LATE_PEAK
    assert trial["identity"]["early_cycles"] == EARLY_CYCLES
    assert trial["identity"]["switch_after_update"] == SWITCH_UPDATE
    assert [s["row"] for s in trial["snapshots"]] == ENDS
    assert trial["snapshots"][EARLY_CYCLES - 1]["epoch"] == SWITCH_EPOCH

    points = {}
    prefix_steps = audit.read_steps(OUT / "prefix", 1, PREFIX_STEPS)
    cycle_starts = [HALF, *ENDS[:-1]]
    for phase in VARIANTS:
        folder = OUT / phase
        train_steps = audit.read_steps(folder, PREFIX_STEPS + 1, RECIPE["updates"])
        snapshots = audit.load_json(folder / "complete.json")["snapshots"]
        assert [s["row"] for s in snapshots] == ENDS
        if phase == PHASE:
            cycle = 0
            for i, row in enumerate(train_steps, PREFIX_STEPS):
                end = BATCHES[i][1]
                lr, wd = learning_rates(i, end, cycle_starts[cycle], ENDS[cycle], peak_at(end))
                assert math.isclose(float(row["lr_multiplier"]), lr, rel_tol=0., abs_tol=1e-13)
                assert math.isclose(float(row["wd_multiplier"]), wd, rel_tol=0., abs_tol=1e-13)
                cycle += end == ENDS[cycle]
            assert cycle == len(ENDS)
        points[phase] = audit.epoch_curves(prefix_steps, prefix["snapshots"], phase, train_steps, snapshots)
    audit.write_csv(DEST / "learning_curves_comparison.csv", [row for path in points.values() for row in path])
    plot_curves(points)
    print("COMPLETE_CURVE", DEST / "training_validation_curves.png", flush=True)

    fitting.fit(PHASE, workers=4)
    by_phase = {PHASE: audit.audit_fits(PHASE, trial)}
    previous = audit.load_json(OUT / PREVIOUS_SWITCH / "comparison.json")
    assert previous["recipe"] == RECIPE
    for phase in VARIANTS[:-1]:
        by_phase[phase] = previous["ensemble_scores"][phase]
    assert all([x["k"] for x in path] == list(range(1, len(ENDS) + 1)) for path in by_phase.values())
    audit.write_csv(DEST / "ensemble_nll_by_k.csv", [r for v in VARIANTS for r in by_phase[v]])
    plot_k(by_phase)
    train_summary = {}
    for phase, path in points.items():
        cycle = [r for r in path if r["update"] > PREFIX_STEPS]
        cycle_tokens = sum(r["interval_target_tokens"] for r in cycle)
        training_nll = sum(r["interval_target_tokens"] * r["training_nll"] for r in cycle) / cycle_tokens
        train_summary[phase] = dict(switch_point_validation_nll=cycle[EARLY_CYCLES - 1]["validation_nll"],
                                    final_validation_nll=cycle[-1]["validation_nll"],
                                    cycle_training_nll=training_nll,
                                    selected_epoch=by_phase[phase][0]["best_single_snapshot_epoch"])
    pattern = zip(trial["snapshots"][:EARLY_CYCLES], base["snapshots"][:EARLY_CYCLES], strict=True)
    early_deltas = [new["val"]["nll"] - old["val"]["nll"] for new, old in pattern]
    atomic_json(DEST / "comparison.json",
                dict(recipe=RECIPE, switch_after_cycles=EARLY_CYCLES, switch_epoch=SWITCH_EPOCH,
                     max_pre_switch_snapshot_delta=max(map(abs, early_deltas)),
                     training=train_summary, ensemble_scores=by_phase))
    print("COMPLETE_COMPARISON", DEST, flush=True)


def plot_curves(points):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.0), layout="constrained",
                             gridspec_kw={"width_ratios": [1.13, 1]})
    fig.suptitle("Training and validation NLL after delaying the peak increase",
                 x=.08, ha="left", fontsize=17, weight="bold")
    for row, (metric, axis_label) in enumerate((("training_nll", "Training NLL (nats)"),
                                               ("validation_nll", "Validation NLL (nats)"))):
        for column, axis in enumerate(axes[row]):
            audit.style(axis)
            axis.axvline(RECIPE["prefix_epochs"], color="#858b94", lw=1., ls="--")
            if column == 1:
                axis.axvline(SWITCH_EPOCH, color=COLORS[PHASE], alpha=.55, lw=1., ls=":")
            prefix = [p for p in points["original"] if p["update"] <= PREFIX_STEPS and p[metric] is not None]
            axis.plot([p["epoch"] for p in prefix], [p[metric] for p in prefix],
                      color="#4b5563", lw=1.8, label="Shared pre-cycle training")
            for phase in VARIANTS:
                branch = [prefix[-1], *(p for p in points[phase] if p["update"] > PREFIX_STEPS)]
                axis.plot([p["epoch"] for p in branch], [p[metric] for p in branch],
                          color=COLORS[phase], ls=STYLES.get(phase, "-"), lw=1.8,
                          marker="o", ms=2.6, label=LABELS[phase])
            axis.set_ylabel(axis_label)
            if row == 1:
                axis.set_xlabel("Training progress (epochs)")
            if column == 0:
                axis.set_xlim(-1, RECIPE["R"] + 1)
            else:
                visible = [p[metric] for path in points.values() for p in path
                           if p["epoch"] >= RECIPE["prefix_epochs"] - 1 and p[metric] is not None]
                pad = max(.01, .08 * (max(visible) - min(visible)))
                axis.set(xlim=(RECIPE["prefix_epochs"] - 1, RECIPE["R"] + .5),
                         ylim=(min(visible) - pad, max(visible) + pad))
    axes[0, 0].set_title("Full trajectory", loc="left", fontsize=11)
    axes[0, 1].set_title("Cycle phase detail", loc="left", fontsize=11)
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=9)
    fig.savefig(DEST / "training_validation_curves.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot_k(by_phase):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.8, 6), sharex=True,
                                     layout="constrained", gridspec_kw={"height_ratios": [2.1, 1]})
    fig.suptitle("Validation NLL by snapshot budget", x=.11, ha="left", fontsize=17, weight="bold")
    base = np.array([r["validation_nll"] for r in by_phase["original"]])
    for phase in VARIANTS:
        rows = by_phase[phase]
        k = [r["k"] for r in rows]
        nll = np.array([r["validation_nll"] for r in rows])
        style = dict(color=COLORS[phase], ls=STYLES.get(phase, "-"), marker="o", lw=1.8, ms=2.6)
        top.plot(k, nll, label=LABELS[phase], **style)
        if phase != "original":
            bottom.plot(k, nll - base, **style)
    bottom.axhline(0, color="#858b94", ls="--", lw=1.)
    top.set_ylabel("Validation NLL (nats)")
    bottom.set(xlabel="Snapshot budget k", ylabel="Δ vs original\n(nats)", xticks=audit.HEADLINE_K,
               xlim=(.3, len(ENDS) + .8))
    top.legend(frameon=False)
    for axis in (top, bottom):
        audit.style(axis)
    fig.savefig(DEST / "ensemble_nll_by_k.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    compare()
