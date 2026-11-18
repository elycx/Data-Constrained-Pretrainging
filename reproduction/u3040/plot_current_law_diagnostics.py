"""Visualize fit, blocked validation, and selection errors of the current law."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

import fit_law as law

OUT = law.OUT
MODEL = "shared_gate_U0"
DATASETS = (20_000_000, 30_000_000, 40_000_000)
COLORS = ("#7461A8", "#00847E", "#C5652B")
NAVY = "#15314b"


def csv_rows(name):
    with (OUT / f"{name}.csv").open() as source:
        return list(csv.DictReader(source))


def figure(title, shape=(2, 2), figsize=(10, 7.2), **kwargs):
    fig, axes = plt.subplots(*shape, figsize=figsize, layout="constrained", **kwargs)
    fig.suptitle(title, fontsize=19, fontweight="bold", color=NAVY)
    return fig, axes


def scatter(ax, actual, predicted, dataset, xlabel, ylabel, title):
    lo = min(actual.min(), predicted.min())
    hi = max(actual.max(), predicted.max())
    pad = (hi - lo) * .05
    limits = (lo - pad, hi + pad)
    ax.plot(limits, limits, "--", color=".6", lw=1)
    for u, color in zip(DATASETS, COLORS):
        keep = dataset == u
        ax.scatter(actual[keep], predicted[keep], color=color, s=12, alpha=.58,
                   linewidths=0, label=f"U = {u//1_000_000}M")
    ax.set(xlim=limits, ylim=limits, xlabel=xlabel, ylabel=ylabel, title=title)


def fit_figure(points, bases, params, summary):
    bp, gp, _ = params
    u = np.array([p["U"] for p in points])
    y = np.array([p["validation_nll"] for p in points])
    yhat = law.predict(points, params)
    fig, axes = figure("Current scaling law · pooled fit")
    scatter(axes[0, 0], y, yhat, u, "Observed NLL", "Predicted NLL",
            f"Final validation loss · RMSE {summary['train']['RMSE']:.4f}")
    axes[0, 0].legend(frameon=False, fontsize=8)

    ax = axes[0, 1]
    for uu, color in zip(DATASETS, COLORS):
        keep = u == uu
        ax.scatter([p["R"] for p, show in zip(points, keep) if show],
                   (yhat-y)[keep], color=color, s=12, alpha=.58, linewidths=0)
    ax.axhline(0, ls="--", lw=1, color=".55")
    ax.set(xscale="log", xlabel="Training repeats per trajectory R",
           ylabel="Predicted − observed NLL", title="Pooled residuals vs. training duration")

    base_y = np.array([r["single_val"] for r in bases])
    base_hat = law.base_value(law.inputs(bases), bp)
    scatter(axes[1, 0], base_y, base_hat, np.array([r["U"] for r in bases]),
            "Observed single-snapshot NLL", "Predicted baseline NLL",
            f"Single-trajectory baseline · {len(bases)} recipes")
    averaged = [r for r in points if r["k"] > 1]
    observed = np.array([r["averaging_gain"] for r in averaged])
    predicted = law.gain_value(law.inputs(averaged), gp)
    scatter(axes[1, 1], observed, predicted, np.array([r["U"] for r in averaged]),
            "Observed averaging gain (nats)", "Predicted averaging gain (nats)",
            f"Snapshot + cross-trajectory averaging · {len(averaged)} points")
    return fig


def validation_figure(cv, points, summary):
    splits = ("U", "C", "N", "U_B", "recipe5")
    labels = ("Dataset size", "Training budget", "Model size",
              "Dataset + per-run budget", "Recipe (5 folds)")
    fig, (bars, *rest) = figure("Current scaling law · blocked validation")
    totals = bars[0]
    values = [summary["cv"][s]["metrics"]["RMSE"] for s in splits]
    totals.barh(labels[::-1], values[::-1], color="#437B94")
    pooled = summary["train"]["RMSE"]
    totals.axvline(pooled, color="#8F572B", ls="--", label=f"Pooled fit ({pooled:.3f})")
    totals.set(xlim=(0,.173), xlabel="NLL RMSE", title="All 547 validation points")
    for j, value in enumerate(values[::-1]):
        totals.text(value+.003,j,f"{value:.3f}",va="center",fontsize=8)
    totals.legend(frameon=False,fontsize=8)

    grouped = {}
    for split in splits:
        group = [r for r in cv if r["split"] == split]
        assert len(group) == len(points)
        assert all(
            tuple(int(r[k]) for k in ("U","C","N","M","k")) ==
            tuple(p[k] for k in ("U","C","N","M","k"))
            and float(r["actual"]) == p["validation_nll"]
            for r,p in zip(group,points)
        )
        grouped[split] = np.array([float(r["predicted"])-float(r["actual"]) for r in group])

    ax=bars[1]
    dataset=np.array([r["U"] for r in points])
    width=.24
    for j,(u,color) in enumerate(zip(DATASETS,COLORS)):
        rmse=[np.sqrt(np.mean(grouped[s][dataset==u]**2)) for s in splits]
        ax.bar(np.arange(len(splits))+(j-1)*width,rmse,width,color=color,
               label=f"U = {u//1_000_000}M")
    ax.set(xticks=range(len(splits)),xticklabels=("U","C","N","U + B","Recipe"),
           ylabel="Held-out NLL RMSE",title="Error by dataset size")
    ax.legend(frameon=False,fontsize=8)

    r = np.array([p["R"] for p in points])
    for ax, split, title in zip(rest[0],("U","C"),("Leave a dataset size out","Leave a training budget out")):
        for u,color in zip(DATASETS,COLORS):
            keep=dataset==u
            ax.scatter(r[keep],grouped[split][keep],color=color,s=13,alpha=.57,linewidths=0)
        ax.axhline(0,color=".6",ls="--",lw=1)
        ax.set(xscale="log",xlabel="Training repeats per trajectory R",
               ylabel="Predicted − observed NLL",title=title)
    return fig


def selection_figure(summary):
    fig,axes=figure("Current scaling law · impact on configuration choice", (1,2),(10,4.3))
    splits=("U","C","N","U_B","recipe5")
    x=np.arange(len(splits))
    scores=[summary["cv"][s]["ranking"] for s in splits]
    labels=("U","C","N","U + B","Recipe")
    ax=axes[0]
    hits=[v["joint_hit"] for v in scores]
    ax.bar(x,hits,color="#437B94",width=.65)
    for idx,(hit,score) in enumerate(zip(hits,scores)):
        ax.text(idx,hit+1,f"{hit}/{score['n']}",ha="center",fontsize=9)
    ax.set(xticks=x,xticklabels=labels,ylim=(0,50),ylabel="Joint N,M matches",
           title="Agreement with the best measured validation NLL")
    ax=axes[1]
    for offset,key,label,color in [(-.17,"mean_regret","Mean","#00847E"),
                                   (.17,"max_regret","Maximum","#C5652B")]:
        ax.bar(x+offset,[score[key] for score in scores],.32,label=label,color=color)
    ax.set(xticks=x,xticklabels=labels,ylabel="Additional validation NLL (nats)",
           title="Loss from using the law to choose N,M")
    ax.legend(frameon=False,fontsize=8)
    fig.supxlabel("48 measured U30M / U40M budget combinations · uses each candidate’s actual k",
                  fontsize=9,color="#546478")
    return fig


def main():
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    summary=json.loads((OUT/"law_summary.json").read_text())["models"][MODEL]
    fit=summary["fit"]
    params=([fit["base"]["parameters"][name] for name in law.BASE_NAMES],
            [fit["gain"]["parameters"][name] for name in law.GAIN_NAMES],
            fit["selection_H"])
    points=law.read("validation_points")
    cv=[r for r in csv_rows("cv_predictions") if r["model"]==MODEL]
    plots={
        "current_law_pooled_fit":fit_figure(points,law.read("single_seed0_recipes"),params,summary),
        "current_law_blocked_validation":validation_figure(cv,points,summary),
        "current_law_selection_error":selection_figure(summary),
    }
    with PdfPages(OUT/"current_law_diagnostics.pdf") as pdf:
        for name,fig in plots.items():
            pdf.savefig(fig)
            fig.savefig(OUT/f"{name}.png",dpi=185)
            plt.close(fig)


if __name__=="__main__":
    main()
