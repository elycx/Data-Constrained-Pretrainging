"""Audit held-out scores, assemble complete curves and plot the paired sweep."""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator

from cim_common import atomic_json, digest
from recipe import ENDS, HALF, OUT, PEAKS, PREFIX_EVAL_ROWS, PREFIX_STEPS, RECIPE, ROWS

COLORS = {"original": "#2166a5", "peak_1p2": "#d07624", "peak_1p4": "#167f73"}
LABELS = {"original": "Original peak", "peak_1p2": "1.2× peak", "peak_1p4": "1.4× peak"}
HEADLINE_K = (1, 2, 4, 8, 16, 32, len(ENDS))


def load_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def checked_arrays(snapshots, split):
    arrays = []
    for point in snapshots:
        meta = point[split]
        file = Path(meta["path"])
        assert file.stat().st_size == meta["tokens"] * 4 and digest(file) == meta["sha256"]
        array = np.memmap(file, dtype=np.float32, mode="r")
        assert np.isfinite(array).all()
        assert abs(-array.mean(dtype=np.float64) - meta["nll"]) < 1e-9
        arrays.append(array)
    return arrays


def read_steps(folder, first, last):
    with (folder / "training_steps.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert [int(row["update"]) for row in rows] == list(range(first, last + 1))
    assert all(math.isfinite(float(row["training_nll"])) for row in rows)
    return rows


def epoch_curves(prefix_steps, prefix_snapshots, phase, branch_steps, branch_snapshots):
    steps = prefix_steps + branch_steps
    result = []
    start = 0
    for point in prefix_snapshots + branch_snapshots:
        end = point["update"]
        interval = steps[start:end]
        n = sum(int(p["target_tokens"]) for p in interval)
        train = sum(float(p["training_nll"]) * int(p["target_tokens"]) for p in interval) / n if n else None
        result.append(dict(phase=phase, cycle_peak=PEAKS[phase], update=end, epoch=point["epoch"],
                           interval_target_tokens=n, training_nll=train, validation_nll=point["val"]["nll"]))
        start = end
    assert start == len(steps)
    assert sum(p["interval_target_tokens"] for p in result) == RECIPE["training_target_tokens"]
    return result


def mixture_nll(arrays, weights, chunk=65536):
    """Evaluate every selected mixture using the same FP64 probability sum."""
    n = len(arrays[0])
    assert all(len(a) == n for a in arrays)
    total = np.zeros(len(weights), dtype=np.float64)
    for offset in range(0, n, chunk):
        block = np.stack([a[offset:offset + chunk] for a in arrays]).astype(np.float64)
        shift = block.max(axis=0)
        probability = np.exp(block - shift)
        mixture = weights @ probability
        assert np.isfinite(mixture).all() and (mixture > 0).all()
        total -= (np.log(mixture) + shift).sum(axis=1)
    return total / n


def audit_fits(phase, training):
    folder = OUT / phase
    fit = load_json(folder / "weighted_greedy.json")
    assert fit["manifest"]["training_sha256"] == digest(folder / "complete.json")
    snapshots, path = training["snapshots"], fit["path"]
    assert len(snapshots) == len(path) == len(ENDS)
    weights = np.zeros((len(path), len(path)), dtype=np.float64)
    for k, item in enumerate(path, 1):
        subset = item["subset"]
        assert len(subset) == k and len(set(subset)) == k
        assert item["gap"] <= item["solver"]["gap_tol"]
        assert item["ids"] == [f"{phase}:s{snapshots[i]['index']:03d}" for i in subset]
        weights[k - 1, subset] = item["weights"]
    assert (weights >= 0).all() and np.allclose(weights.sum(axis=1), 1., rtol=0., atol=1e-12)

    calibration = mixture_nll(checked_arrays(snapshots, "calib"), weights)
    validation = mixture_nll(checked_arrays(snapshots, "val"), weights)
    np.testing.assert_allclose(calibration, [p["loss"] for p in path], rtol=0., atol=1e-9)
    assert np.all(np.diff(calibration) <= 1e-7)
    rows = [dict(phase=phase, cycle_peak=PEAKS[phase], k=k, actual_k=int(np.count_nonzero(w)),
                 calibration_nll=float(c), validation_nll=float(v),
                 best_single_snapshot_epoch=snapshots[path[0]["subset"][0]]["epoch"],
                 gain_from_k1=float(validation[0] - v))
            for k, (w, c, v) in enumerate(zip(weights, calibration, validation, strict=True), 1)]
    print(f"AUDITED {phase} k=1..{len(rows)} final_single={snapshots[-1]['val']['nll']:.8f}", flush=True)
    return rows


def style(axis):
    axis.grid(axis="y", color="#d9dfe5", alpha=.75)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)


def plot_curves(curves):
    start = RECIPE["prefix_epochs"]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.0), layout="constrained",
                             gridspec_kw={"width_ratios": [1.13, 1]})
    fig.suptitle("Training and validation NLL across cycle peak learning rates", x=.08,
                 ha="left", fontsize=17, weight="bold")
    for row_id, (metric, label) in enumerate((("training_nll", "Training NLL (nats)"),
                                              ("validation_nll", "Validation NLL (nats)"))):
        for col_id, ax in enumerate(axes[row_id]):
            style(ax)
            ax.axvline(start, color="#7a808a", lw=1., ls="--")
            prefix = [p for p in curves["original"] if p["update"] <= PREFIX_STEPS and p[metric] is not None]
            ax.plot([p["epoch"] for p in prefix], [p[metric] for p in prefix],
                    color="#4b5563", lw=1.8, label="Shared pre-cycle training")
            for phase, rows in curves.items():
                branch = [prefix[-1], *(p for p in rows if p["update"] > PREFIX_STEPS)]
                ax.plot([p["epoch"] for p in branch], [p[metric] for p in branch],
                        color=COLORS[phase], lw=1.7, marker="o", ms=2.5, label=LABELS[phase])
            ax.set_ylabel(label)
            if row_id == 1:
                ax.set_xlabel("Training progress (epochs)")
            if col_id == 0:
                ax.set(xlim=(-1., RECIPE["R"] + 1.))
                ax.xaxis.set_major_locator(MultipleLocator(12))
            else:
                visible = [p[metric] for path in curves.values() for p in path
                           if p["epoch"] >= start - 1 and p[metric] is not None]
                padding = max(.01, .08 * (max(visible) - min(visible)))
                ax.set(xlim=(start - 1., RECIPE["R"] + .5),
                       ylim=(min(visible) - padding, max(visible) + padding))
                ax.xaxis.set_major_locator(MultipleLocator(8))
    axes[0, 0].set_title("Full trajectory", loc="left", fontsize=11)
    axes[0, 1].set_title("Cycle phase detail", loc="left", fontsize=11)
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=9)
    fig.savefig(OUT / "training_validation_curves.png", dpi=160, facecolor="white")
    plt.close(fig)


def plot_ensembles(by_phase):
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(8.7, 6.1),
                                     layout="constrained", gridspec_kw={"height_ratios": [2.1, 1]})
    fig.suptitle("Validation NLL by snapshot budget", x=.11, ha="left", fontsize=17, weight="bold")
    base = np.array([r["validation_nll"] for r in by_phase["original"]])
    for phase, rows in by_phase.items():
        k = [r["k"] for r in rows]
        y = np.array([r["validation_nll"] for r in rows])
        top.plot(k, y, "-o", lw=1.9, ms=2.8, color=COLORS[phase], label=LABELS[phase])
        if phase != "original":
            bottom.plot(k, y - base, "-o", lw=1.8, ms=2.8, color=COLORS[phase])
    bottom.axhline(0, color="#7a808a", lw=1., ls="--")
    top.set_ylabel("Validation NLL (nats)")
    bottom.set(xlabel="Snapshot budget k", ylabel="Δ vs original\n(nats)", xticks=HEADLINE_K,
               xlim=(.3, len(ENDS) + .8))
    top.legend(frameon=False)
    for axis in (top, bottom):
        style(axis)
    fig.savefig(OUT / "ensemble_nll_by_k.png", dpi=160, facecolor="white")
    plt.close(fig)


def report():
    prefix_folder = OUT / "prefix"
    prefix = load_json(prefix_folder / "complete.json")
    prefix_points = prefix["snapshots"]
    assert prefix["rows"] == HALF and prefix["step"] == PREFIX_STEPS
    assert [p["row"] for p in prefix_points] == [0, *PREFIX_EVAL_ROWS]
    assert prefix["identity"]["common"]["recipe"] == RECIPE
    checked_arrays(prefix_points, "val")
    prefix_steps = read_steps(prefix_folder, 1, PREFIX_STEPS)
    curves, ensemble_scores, final = {}, {}, {}
    for phase, peak in PEAKS.items():
        folder = OUT / phase
        training = load_json(folder / "complete.json")
        assert training["identity"]["common"] == prefix["identity"]["common"]
        assert training["identity"]["cycle_peak"] == peak
        assert training["rows"] == ROWS and training["step"] == RECIPE["updates"]
        assert [p["row"] for p in training["snapshots"]] == ENDS
        steps = read_steps(folder, PREFIX_STEPS + 1, RECIPE["updates"])
        curves[phase] = epoch_curves(prefix_steps, prefix_points, phase, steps, training["snapshots"])
        ensemble_scores[phase] = audit_fits(phase, training)
        cycle = [p for p in curves[phase] if p["update"] > PREFIX_STEPS]
        best_cycle = min(cycle, key=lambda p: p["validation_nll"])
        final[phase] = dict(final_validation_nll=cycle[-1]["validation_nll"],
                            final_interval_training_nll=cycle[-1]["training_nll"],
                            best_validation_nll=best_cycle["validation_nll"],
                            best_validation_epoch=best_cycle["epoch"],
                            headline=[r for r in ensemble_scores[phase] if r["k"] in HEADLINE_K])

    write_csv(OUT / "learning_curves.csv", [r for rows in curves.values() for r in rows])
    write_csv(OUT / "ensemble_nll_by_k.csv", [r for rows in ensemble_scores.values() for r in rows])
    plot_curves(curves)
    plot_ensembles(ensemble_scores)
    atomic_json(OUT / "summary.json", dict(recipe=RECIPE, final=final))
    print("COMPLETE_REPORT", OUT, flush=True)


if __name__ == "__main__":
    report()
