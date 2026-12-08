"""Compare constant plateau WD with ramped plateau WD and the original baseline."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
import numpy as np

import fit as fitting
import report as audit
from cim_common import U, atomic_json, digest, targets_at
from cycle_spec import CYCLE_ENDS, EPOCH_STARTS, MATCHED_INDICES, PHASE, PLATEAU_ENDS, phase_rates
from recipe import BATCHES, ENDS, OUT, PREFIX_STEPS, RECIPE

DEST = OUT / PHASE
BASELINE = "original"
WD_RAMP = "plateau_decay_2epoch"
VARIANTS = (BASELINE, WD_RAMP, PHASE)
COLORS = {BASELINE: "#2166a5", WD_RAMP: "#c46d28", PHASE: "#178475"}
LABELS = {BASELINE: "1-epoch decay", WD_RAMP: "2-epoch, ramped plateau WD",
          PHASE: "2-epoch, constant plateau WD"}


def matched_fit(phase):
    training_path = OUT / phase / "complete.json"
    training = audit.load_json(training_path)
    assert training["identity"]["common"]["recipe"] == RECIPE
    snapshots = [training["snapshots"][i] for i in MATCHED_INDICES]
    assert [snap["row"] for snap in snapshots] == CYCLE_ENDS
    folder = DEST / "matched" / phase
    folder.mkdir(exist_ok=True, parents=True)
    receipt = dict(training_sha256=digest(training_path), rows=CYCLE_ENDS, solver=fitting.SOLVER,
                   scorer_sha256=digest(Path(__file__)))
    complete = folder / "complete.json"
    if complete.exists():
        previous = audit.load_json(complete)
        assert previous["manifest"] == receipt
        print("PRESERVE_MATCHED_FIT", phase, flush=True)
        return previous["scores"]
    calib = audit.checked_arrays(snapshots, "calib")
    ids = [f"{phase}:s{snap['index']:03d}" for snap in snapshots]
    fits = fitting.ProgressFits(np.stack(calib), ids, folder / "fits")
    assert fits.backend == "cpu"
    print(f"FITTING_MATCHED {phase} candidates={len(ids)}", flush=True)
    path, trace = fitting.cpu_greedy(fits, 4)
    weights = np.zeros((len(path), len(snapshots)), dtype=np.float64)
    for k, item in enumerate(path, 1):
        assert len(item["subset"]) == k and item["gap"] <= fitting.SOLVER["gap_tol"]
        weights[k-1, item["subset"]] = item["weights"]
    assert (weights >= 0).all() and np.allclose(weights.sum(axis=1), 1., atol=1e-12, rtol=0.)
    calibration = audit.mixture_nll(calib, weights)
    validation = audit.mixture_nll(audit.checked_arrays(snapshots, "val"), weights)
    np.testing.assert_allclose(calibration, [p["loss"] for p in path], rtol=0., atol=1e-9)
    chosen_epoch = snapshots[path[0]["subset"][0]]["epoch"]
    result = [dict(phase=phase, cycle_peak=1., k=k, actual_k=int(np.count_nonzero(w)),
                   calibration_nll=float(c), validation_nll=float(v),
                   best_single_snapshot_epoch=chosen_epoch, gain_from_k1=float(validation[0] - v))
              for k, (w,c,v) in enumerate(zip(weights, calibration, validation, strict=True), 1)]
    atomic_json(complete, dict(manifest=receipt, candidates=snapshots, path=path, trace=trace, scores=result))
    print("COMPLETE_MATCHED_FIT", phase, flush=True)
    return result


def audit_rates(previous, trial):
    ordinal = 0
    changed_wd = 0
    for i, (base, row) in enumerate(zip(previous, trial, strict=True), PREFIX_STEPS):
        assert base["update"] == row["update"] and base["target_tokens"] == row["target_tokens"]
        end = BATCHES[i][1]
        start, stop = EPOCH_STARTS[ordinal], ENDS[ordinal]
        lr, wd = phase_rates(i, end, start, stop)
        assert float(row["lr_multiplier"]) == float(base["lr_multiplier"]) == lr
        base_wd = float(base["wd_multiplier"])
        assert float(row["wd_multiplier"]) == wd == (1. if stop in PLATEAU_ENDS else base_wd)
        changed_wd += wd != base_wd
        ordinal += end == stop
    assert ordinal == len(ENDS)
    return changed_wd


def compare():
    # Provide the new phase to the original scorer without changing the frozen recipe.
    fitting.PEAKS = {**fitting.PEAKS, PHASE: 1.}
    audit.PEAKS = {**audit.PEAKS, WD_RAMP: 1., PHASE: 1.}
    prefix = audit.load_json(OUT / "prefix/complete.json")
    prefix_steps = audit.read_steps(OUT / "prefix", 1, PREFIX_STEPS)
    runs, steps, points = {}, {}, {}
    for p in VARIANTS:
        folder = OUT / p
        complete = audit.load_json(folder / "complete.json")
        assert complete["identity"]["common"] == prefix["identity"]["common"]
        assert complete["step"] == RECIPE["updates"] and complete["rows"] == RECIPE["rows"]
        assert [s["row"] for s in complete["snapshots"]] == ENDS
        runs[p] = complete
        steps[p] = audit.read_steps(folder, PREFIX_STEPS + 1, RECIPE["updates"])
        points[p] = audit.epoch_curves(prefix_steps, prefix["snapshots"], p, steps[p], complete["snapshots"])
    assert runs[PHASE]["identity"]["two_epoch_cycle_ends"] == CYCLE_ENDS
    assert runs[PHASE]["identity"]["plateau_epoch_ends"] == sorted(PLATEAU_ENDS)
    assert runs[PHASE]["identity"]["plateau_wd"] == 1.
    assert runs[WD_RAMP]["identity"]["two_epoch_cycle_ends"] == CYCLE_ENDS
    assert runs[WD_RAMP]["identity"]["plateau_epoch_ends"] == sorted(PLATEAU_ENDS)
    changed_wd = audit_rates(steps[WD_RAMP], steps[PHASE])
    print(f"AUDITED_RATES all LR equal; changed {changed_wd} plateau WD updates", flush=True)
    audit.write_csv(DEST / "learning_curves_comparison.csv", [r for path in points.values() for r in path])
    plot_curves(points)
    print("COMPLETE_CURVE", DEST / "training_validation_curves.png", flush=True)

    fitting.fit(PHASE, workers=4)
    from_all_epochs = audit.audit_fits(PHASE, runs[PHASE])
    prior = audit.load_json(OUT / WD_RAMP / "comparison.json")
    assert prior["recipe"] == RECIPE
    pools = prior["ensemble_scores"]
    pools["all_epoch_ends"][PHASE] = from_all_epochs
    pools["paired_cycle_ends"][PHASE] = matched_fit(PHASE)
    for pool, arms in pools.items():
        expected = len(ENDS) if pool == "all_epoch_ends" else len(CYCLE_ENDS)
        assert list(arms) == list(VARIANTS)
        assert all([r["k"] for r in path] == list(range(1, expected + 1)) for path in arms.values())
    audit.write_csv(DEST / "ensemble_nll_by_k.csv",
                    [dict(pool=pool, **record) for pool, arms in pools.items()
                     for path in arms.values() for record in path])
    plot_k(pools)

    summary = {}
    for p, path in points.items():
        post = [r for r in path if r["update"] > PREFIX_STEPS]
        assert len(post) == len(ENDS)
        count = sum(r["interval_target_tokens"] for r in post)
        total_nll = sum(r["interval_target_tokens"] * r["training_nll"] for r in post)
        summary[p] = dict(final_validation_nll=post[-1]["validation_nll"],
                          cycle_training_nll=total_nll/count,
                          plateau_end_avg_validation_nll=float(np.mean(
                              [s["val"]["nll"] for s in runs[p]["snapshots"] if s["row"] in PLATEAU_ENDS])),
                          paired_end_avg_validation_nll=float(np.mean(
                              [s["val"]["nll"] for s in runs[p]["snapshots"] if s["row"] in CYCLE_ENDS[:-1]])))
    atomic_json(DEST / "comparison.json",
                dict(recipe=RECIPE, plateau_epochs=len(PLATEAU_ENDS), complete_two_epoch_cycles=len(CYCLE_ENDS)-1,
                     plateau_wd=1., changed_wd_updates=changed_wd, tail_short_decay=True,
                     training=summary, ensemble_scores=pools))
    print("COMPLETE_COMPARISON", DEST, flush=True)


def plot_curves(points):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.0), layout="constrained",
                             gridspec_kw={"width_ratios": [1.13, 1]})
    fig.suptitle("Training and validation NLL with constant plateau weight decay", x=.08,
                 ha="left", fontsize=17, weight="bold")
    for row, (metric, label) in enumerate((("training_nll", "Training NLL (nats)"),
                                           ("validation_nll", "Validation NLL (nats)"))):
        for col, axis in enumerate(axes[row]):
            audit.style(axis)
            start = RECIPE["prefix_epochs"]
            axis.axvline(start, color="#858b94", lw=1., ls="--")
            if col == 1:
                for a, b in zip(EPOCH_STARTS, ENDS, strict=True):
                    if b in PLATEAU_ENDS:
                        axis.axvspan(targets_at(a)/U, targets_at(b)/U, color=COLORS[PHASE], alpha=.075, lw=0)
            prefix = [p for p in points[BASELINE] if p["update"] <= PREFIX_STEPS and p[metric] is not None]
            axis.plot([p["epoch"] for p in prefix], [p[metric] for p in prefix], color="#4b5563",
                      lw=1.8, label="Shared pre-cycle training")
            for variant, path in points.items():
                branch = [prefix[-1], *(p for p in path if p["update"] > PREFIX_STEPS)]
                axis.plot([p["epoch"] for p in branch], [p[metric] for p in branch], "-o",
                          color=COLORS[variant], lw=1.8, ms=2.6, label=LABELS[variant])
            axis.set_ylabel(label)
            if row == 1:
                axis.set_xlabel("Training progress (epochs)")
            if col == 0:
                axis.set_xlim(-1., RECIPE["R"] + 1)
            else:
                visible = [p[metric] for path in points.values() for p in path
                           if p["epoch"] >= start - 1 and p[metric] is not None]
                pad = max(.01, .08 * (max(visible) - min(visible)))
                axis.set(xlim=(start - 1, RECIPE["R"] + .5),
                         ylim=(min(visible) - pad, max(visible) + pad))
    axes[0, 0].set_title("Full trajectory", loc="left", fontsize=11)
    axes[0, 1].set_title("Cycle phase detail", loc="left", fontsize=11)
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=9)
    axes[0, 1].legend(handles=[Patch(color=COLORS[PHASE], alpha=.14, label="Stable peak LR epoch")],
                     loc="lower left", frameon=False, fontsize=9)
    fig.savefig(DEST / "training_validation_curves.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot_k(pools):
    fig, axes = plt.subplots(2, 2, figsize=(11.1, 6.1), sharex="col", sharey="row",
                             layout="constrained", gridspec_kw={"height_ratios": [2.1, 1]})
    fig.suptitle("Validation NLL by snapshot budget", x=.09, ha="left", fontsize=17, weight="bold")
    for col, (pool, arms) in enumerate(pools.items()):
        top, delta = axes[:, col]
        reference = np.array([r["validation_nll"] for r in arms[WD_RAMP]])
        for variant, records in arms.items():
            k = [r["k"] for r in records]
            y = np.array([r["validation_nll"] for r in records])
            top.plot(k, y, "-o", color=COLORS[variant], lw=1.8, ms=2.5, label=LABELS[variant])
            if variant != WD_RAMP:
                delta.plot(k, y-reference, "-o", color=COLORS[variant], lw=1.8, ms=2.5)
        top.set_title("All 37 epoch-end snapshots" if pool == "all_epoch_ends"
                      else "19 aligned cycle-end snapshots", loc="left", fontsize=11)
        delta.axhline(0., color="#858b94", lw=1., ls="--")
        ticks = sorted({i for i in (1, 4, 8, 16, 24, 32, len(reference)) if i <= len(reference)})
        delta.set(xlabel="Snapshot budget k", xticks=ticks, xlim=(.3, len(reference) + .8))
        for axis in (top, delta):
            audit.style(axis)
    axes[0, 0].set_ylabel("Validation NLL (nats)")
    axes[1, 0].set_ylabel("Δ vs ramped plateau WD\n(nats)")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.savefig(DEST / "ensemble_nll_by_k.png", dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    compare()
