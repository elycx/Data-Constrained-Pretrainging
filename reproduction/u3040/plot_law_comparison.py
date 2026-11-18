"""Plot the completed U20/30/40M scaling-law comparison from saved outputs."""
from collections import Counter, defaultdict
import csv
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import NullLocator
import numpy as np

import fit_law as law
from predict_separate_ensemble import SUMMARY, predict_loss

OUT = law.OUT
US = (20_000_000, 30_000_000, 40_000_000)
COLORS = dict(zip(US, ("#7461A8", "#00847E", "#D7752A")))
BUDGETS = np.array([.15, .3, .6, 1.2, 2.4, 4.8])
U0, UAMPS = "shared_gate_U0", "shared_gate_Uamps"
OLD = "U20 law, frozen"


def read_csv(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def parameters(model):
    fit = model["fit"]
    base = [fit["base"]["parameters"][key] for key in law.BASE_NAMES]
    gain = [fit["gain"]["parameters"][key] for key in law.GAIN_NAMES]
    return base, gain, fit["selection_H"]


def fit_figure(points, models, old, cv):
    u = np.array([p["U"] for p in points])
    y = np.array([p["validation_nll"] for p in points])
    frozen = np.array([predict_loss(p["N"], p["R"], p["M"], p["k"], summary=old)
                       for p in points])
    preds = {name: law.predict(points, parameters(model)) for name, model in models.items()}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    fig.suptitle("Scaling law fit and generalization", fontsize=19, fontweight="bold")
    for ax, values, title in zip(axes[0], (frozen, preds[U0]),
                                 (OLD, "U-aware law, pooled fit")):
        limits = [min(y.min(), frozen.min()) - .03, max(y.max(), frozen.max()) + .03]
        ax.plot(limits, limits, color=".55", linestyle="--", linewidth=1)
        for uu in US:
            idx = u == uu
            ax.scatter(y[idx], values[idx], s=12, alpha=.55, color=COLORS[uu],
                       label=f"U={uu//1_000_000}M")
        ax.set(xlim=limits, ylim=limits, xlabel="Observed validation NLL",
               ylabel="Predicted validation NLL", title=title)
    axes[0, 0].legend(frameon=False)
    ax = axes[1, 0]
    x = np.arange(3)
    for offset, values, label in [
        (-.24, [law.metrics(y[u == uu], frozen[u == uu])["RMSE"] for uu in US], "Frozen U20 law"),
        (0, [law.metrics(y[u == uu], preds[U0][u == uu])["RMSE"] for uu in US], "U-aware pooled fit"),
        (.24, [fold["metrics"]["RMSE"] for fold in models[U0]["cv"]["U"]["folds"]], "U-aware leave-U-out"),
    ]:
        ax.bar(x + offset, values, width=.22, label=label)
    ax.set(xticks=x, xticklabels=["20M", "30M", "40M"], xlabel="Dataset size U",
           ylabel="NLL RMSE", title="Error by dataset size")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1, 1]
    splits = ["U", "C", "N", "U_B", "recipe5"]
    for name, color, marker, label in [(U0, "#174D6C", "o", "U in baseline"),
                                      (UAMPS, "#C5534E", "x", "U in baseline and gains")]:
        ax.plot(splits, [models[name]["cv"][s]["metrics"]["RMSE"] for s in splits],
                marker=marker, linestyle="none", ms=8, color=color, label=label)
    ax.set(ylabel="Held-out NLL RMSE", title="Blocked validation across all 547 points",
           ylim=(0, .17))
    ax.legend(frameon=False, fontsize=8)
    by_u = {}
    for uu in US:
        idx = u == uu
        held = [r for r in cv if r["model"] == U0 and r["split"] == "U" and int(r["U"]) == uu]
        by_u[str(uu)] = {
            "frozen": law.metrics(y[idx], frozen[idx]),
            "pooled": law.metrics(y[idx], preds[U0][idx]),
            "leave_U_out": law.metrics([float(r["actual"]) for r in held],
                                        [float(r["predicted"]) for r in held]),
        }
    return fig, by_u


def gains_figure(points, model, old):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True, layout="constrained")
    fig.suptitle("Does averaging gain still rise with training duration?", fontsize=18, fontweight="bold")
    _, gp, _ = parameters(model)
    groups = [(50_921_472, 4, (US[0],)), (50_921_472, 2, US), (64_806_912, 2, US[1:])]
    ticks_by_panel = ([2, 3, 4, 6], [4, 8, 16, 32], [12, 24, 48])
    for ax, (n, m, datasets), ticks in zip(axes, groups, ticks_by_panel):
        for u in datasets:
            rows = sorted((p for p in points if (p["U"], p["N"], p["M"], p["k"]) ==
                           (u, n, m, 4)), key=lambda p: p["R"])
            r = np.array([p["R"] for p in rows])
            if len(r) < 2:
                continue
            ax.plot(r, [p["averaging_gain"] for p in rows], marker="o", color=COLORS[u],
                    label=f"U={u//1_000_000}M observed")
            grid = np.geomspace(r.min(), r.max(), 100)
            inputs = np.column_stack([np.full_like(grid, n/3e7), grid/16, np.full_like(grid, m),
                                      np.full_like(grid, 4), np.ones_like(grid), np.full_like(grid, u/2e7)])
            ax.plot(grid, law.gain_value(inputs, gp), linestyle="--", color=COLORS[u], alpha=.8)
            if m == 4:
                parts = [predict_loss(n, rr, m, 4, True, old) for rr in grid]
                ax.plot(grid, [p["snapshot_gain"] + p["deep_gain"] for p in parts],
                        color=".35", linestyle=":", label="Frozen U20 gate")
        ax.set(xscale="log", xticks=ticks, xticklabels=[str(tick) for tick in ticks],
               xlabel="Training repeats per trajectory R",
               title=f"N={n/1e6:.1f}M, M={m}, k=4")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_ylabel("Validation NLL gain vs pool-best single")
    fig.supxlabel("Dashed lines show the pooled U-aware law with no explicit U dependence in the gain terms.", fontsize=10)
    return fig


def allocations_figure(rows, optima, historical):
    by_key = defaultdict(list)
    for r in rows:
        if r["feasible"] == "True":
            by_key[tuple(int(r[k]) for k in ("U", "C", "M", "I"))].append(r)
    selected = {key: min(values, key=lambda r: float(r["calibration_nll"]))
                for key, values in by_key.items()}
    stats = {}
    for u in US[1:]:
        counts = Counter()
        for (uu, c, m, i), r in selected.items():
            if uu == u and (u, c, m, 2*i) in selected:
                other = selected[u, c, m, 2*i]
                counts[int(np.sign(int(other["N"]) - int(r["N"])))] += 1
        stats[str(u)] = {k: counts[v] for k, v in (("down", -1), ("flat", 0), ("up", 1))}
    old_rows = [r for r in historical if r["pool"] == "matched" and r["C"] == "200000000000000000"
                and r["M"] == "4"]
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained",
                                   gridspec_kw={"width_ratios": [1, 1.35]})
    fig.suptitle("Compute allocation on the measured grid", fontsize=18, fontweight="bold")
    methods = sorted({r["method"] for r in old_rows})
    method = next(m for m in methods if "greedy" in m.lower())
    old_rows = sorted((r for r in old_rows if r["method"] == method), key=lambda r: int(r["I"]))
    ax.plot([int(r["I"])/1e9 for r in old_rows], [int(r["N"])/1e6 for r in old_rows],
            "o-", color=COLORS[US[0]], label="U20M, C=2e17, M=4")
    for u, style in zip(US[1:], ("o--", "s:")):
        curve = [(i, selected[u, 16*10**17, 2, i]) for i in map(int, BUDGETS * 1e9)
                 if (u, 16*10**17, 2, i) in selected]
        ax.plot([i/1e9 for i, r in curve], [int(r["N"])/1e6 for i, r in curve],
                style, color=COLORS[u], label=f"U{u//1_000_000}M, C=1.6e18, M=2")
    ax.set(xscale="log", xticks=BUDGETS, xticklabels=[str(b) for b in BUDGETS],
           xlabel="Inference budget (GFLOPs/token)", ylabel="Selected model size (M parameters)",
           title="Larger inference budget can select a smaller model")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.legend(frameon=False, fontsize=8)
    cs = sorted({int(r["C"]) for r in optima})
    keys = [(u, c) for u in US[1:] for c in cs]
    lookup = {(int(r["U"]), int(r["C"]), int(r["I"])): (int(r["M"]), int(r["tested_pairs"])) for r in optima}
    matrix = np.array([[lookup[u, c, int(i*1e9)][0] for i in BUDGETS] for u, c in keys])
    heat.imshow(matrix, aspect="auto", cmap=ListedColormap(["#E2E9F0", "#8FC5BC", "#F4BC82"]),
                vmin=.5, vmax=3.5)
    for (i, j), val in np.ndenumerate(matrix):
        u, c = keys[i]
        only_feasible = lookup[u, c, int(BUDGETS[j]*1e9)][1] == 1
        heat.text(j, i, f"{val}*" if only_feasible else str(val),
                  ha="center", va="center", fontsize=10)
    heat.axhline(3.5, color="white", linewidth=3)
    heat.set(xticks=range(len(BUDGETS)), xticklabels=[str(i) for i in BUDGETS],
             yticks=range(len(keys)), yticklabels=[f"U{u//1_000_000}M | C={c:.1e}" for u, c in keys],
             title="Number of trajectories selected on calibration",
             xlabel="Inference budget (GFLOPs/token)")
    fig.supxlabel("* Only one measured configuration fits that inference budget.", fontsize=10)
    return fig, stats


def main():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    points = law.read("validation_points")
    models = json.loads((OUT / "law_summary.json").read_text())["models"]
    old = json.loads(SUMMARY.read_text())
    fit, fit_stats = fit_figure(points, models, old, read_csv(OUT / "cv_predictions.csv"))
    gains = gains_figure(points, models[U0], old)
    allocations, changes = allocations_figure(
        read_csv(OUT / "comparison.csv"), read_csv(OUT / "optima.csv"),
        read_csv(law.ROOT / "reproduction/outputs/inference_n_analysis/optima.csv"))
    with PdfPages(OUT / "law_comparison.pdf") as pdf:
        for name, fig in zip(("law_fit_comparison", "law_gain_vs_repeats", "law_allocation_patterns"),
                             (fit, gains, allocations)):
            pdf.savefig(fig)
            fig.savefig(OUT / f"{name}.png", dpi=180)
            plt.close(fig)
    (OUT / "law_comparison_metrics.json").write_text(
        json.dumps({"fit_by_U": fit_stats, "adjacent_I_changes": changes}, indent=2) + "\n")


if __name__ == "__main__":
    main()
