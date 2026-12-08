"""Compare the current scaling law with held-out losses along saved snapshot paths."""
from collections import defaultdict
import csv
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import numpy as np

import fit_law as law
from measure_snapshot_k import CONFIGS

OUT = law.OUT
MODEL = "shared_gate_U0"
COLORS = ("#007e79", "#9465A2", "#D07530", "#4F72A3")


def key(row):
    return tuple(row[name] for name in ("U", "C", "N", "M", "k"))


def load():
    with (OUT / "snapshot_k_curves.csv").open() as source:
        rows = [{"U": int(r["U"]), "C": int(r["C"]), "N": int(r["N"]),
                 "M": int(r["M"]), "k": int(r["k"]), "R": float(r["R"]),
                 "B": int(r["C"]) // int(r["M"]), "validation_nll": float(r["validation_nll"])}
                for r in csv.DictReader(source)]
    fit = json.loads((OUT / "law_summary.json").read_text())["models"][MODEL]["fit"]
    params = ([fit["base"]["parameters"][name] for name in law.BASE_NAMES],
              [fit["gain"]["parameters"][name] for name in law.GAIN_NAMES],
              fit["selection_H"])
    training = defaultdict(list)
    for row in law.read("validation_points"):
        training[key(row)].append(row["validation_nll"])

    groups = defaultdict(list)
    for row, pred in zip(rows, law.predict(rows, params)):
        row["predicted_nll"] = float(pred)
        row["residual"] = row["predicted_nll"] - row["validation_nll"]
        row["in_pooled_fit"] = any(abs(actual-row["validation_nll"]) < 1e-9
                                  for actual in training[key(row)])
        groups[key(row)[:-1]].append(row)
    for group in groups.values():
        group.sort(key=lambda row: row["k"])
        assert group[0]["k"] == 1
        for row in group:
            row["observed_gain"] = group[0]["validation_nll"] - row["validation_nll"]
            row["predicted_gain"] = group[0]["predicted_nll"] - row["predicted_nll"]
    return rows, groups


def draw(groups, models, value, prediction, title, ylabel):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    fig.suptitle(title, fontsize=19, fontweight="bold", color="#163148")
    for ax, (panel, configs) in zip(axes.flat, CONFIGS.items()):
        for (u,c,m,depth), color in zip(configs, COLORS):
            n = models[depth]
            group = groups[u*10**6,c*10**17,n,m]
            label = dict(zip(CONFIGS, (f"U={u}M", f"C={c}e17", f"N={n/1e6:.1f}M", f"M={m}")))[panel]
            k = [r["k"] for r in group]
            ax.plot(k, [r[value] for r in group], "o-", color=color, lw=1.25, ms=2.8, label=label)
            ax.plot(k, [r[prediction] for r in group], "--", color=color, lw=1.65)
        u,c,m,depth = configs[0]
        n = models[depth]/1e6
        fixed = dict(zip(CONFIGS, (f"C={c}e17, N={n:.1f}M, M={m}",
                                   f"U={u}M, N={n:.1f}M, M={m}",
                                   f"U={u}M, C={c}e17, M={m}",
                                   f"U={u}M, C={c}e17, N={n:.1f}M")))[panel]
        ax.set(title=f"{panel}  |  {fixed}", xlabel="Executed snapshots k", ylabel=ylabel)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", color="#e3e8ec", linewidth=.8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Solid with markers: measured validation loss or gain. Dashed: current law prediction.",
                  fontsize=9.5, color="#536477")
    return fig


def main():
    rows, groups = load()
    with (law.ROOT / "reproduction/plans/u3040_law/models.csv").open() as source:
        models = {int(r["depth"]): int(r["N_paper"]) for r in csv.DictReader(source)}
    plots = [
        ("snapshot_k_law_vs_observed", "validation_nll", "predicted_nll",
         "Snapshot curves · measured vs. predicted", "Validation NLL (nats)"),
        ("snapshot_k_law_gain_vs_observed", "observed_gain", "predicted_gain",
         "Snapshot curves · gain relative to k=1", "Validation NLL gain (nats)"),
    ]
    with PdfPages(OUT / "snapshot_k_law_comparison.pdf") as pdf:
        for filename, value, prediction, title, ylabel in plots:
            fig = draw(groups, models, value, prediction, title, ylabel)
            fig.savefig(OUT / f"{filename}.png", dpi=175)
            pdf.savefig(fig)
            plt.close(fig)
    with (OUT / "snapshot_k_law_predictions.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for label, subset in [("all", rows), ("in fit", [r for r in rows if r["in_pooled_fit"]]),
                          ("extra k points", [r for r in rows if not r["in_pooled_fit"]])]:
        print(label, law.metrics([r["validation_nll"] for r in subset],
                                 [r["predicted_nll"] for r in subset]))
    print("gain", law.metrics([r["observed_gain"] for r in rows],
                              [r["predicted_gain"] for r in rows]))


if __name__ == "__main__":
    main()
