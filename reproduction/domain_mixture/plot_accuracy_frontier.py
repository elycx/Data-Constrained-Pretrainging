"""Plot the English/German Belebele accuracy Pareto frontier at I=4.8G."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import OUTPUT, I_GRID, grid


def main():
    folders = {
        "Bilingual calibration": OUTPUT,
        "English-only calibration": OUTPUT / "selection_general_only",
        "German-only calibration": OUTPUT / "selection_de_only",
    }
    rows = []
    for selection, folder in folders.items():
        for group in grid():
            path = folder / "groups" / f"{group['id']}.json"
            data = json.loads(path.read_text())
            row = next(r for r in data["rows"] if r["I"] == I_GRID[-1] and r["feasible"])
            rows.append(dict(selection=selection, group=group["id"], N=group["N"], M=group["M"], K=row["k"],
                             en_acc=row["belebele_en"], de_acc=row["belebele_de"]))

    def dominates(a, b):
        return (a["en_acc"] >= b["en_acc"] and a["de_acc"] >= b["de_acc"] and
                (a["en_acc"] > b["en_acc"] or a["de_acc"] > b["de_acc"]))

    frontier = [r for r in rows if not any(dominates(other, r) for other in rows)]
    for row in rows:
        row["pareto"] = row in frontier
    out = OUTPUT / "accuracy_frontier_I4p8"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "points.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    colors = {"Bilingual calibration": "#3264a8", "English-only calibration": "#d27d00",
              "German-only calibration": "#16876b"}
    markers = {"Bilingual calibration": "o", "English-only calibration": "s",
               "German-only calibration": "^"}
    fig, ax = plt.subplots(figsize=(10.2, 6.4), layout="constrained")
    for selection in folders:
        subset = [r for r in rows if r["selection"] == selection]
        ax.scatter([r["en_acc"]*100 for r in subset], [r["de_acc"]*100 for r in subset],
                   s=48, marker=markers[selection], color=colors[selection], alpha=.58,
                   label=selection, edgecolors="white", linewidths=.5, zorder=2)

    # Connect unique Pareto coordinates in increasing English accuracy.
    coords = sorted({(r["en_acc"], r["de_acc"]) for r in frontier})
    ax.plot([x*100 for x, _ in coords], [y*100 for _, y in coords], color="#202020",
            linewidth=1.6, zorder=3, label="Pareto frontier")
    ax.scatter([x*100 for x, _ in coords], [y*100 for _, y in coords], s=105,
               facecolors="none", edgecolors="#111111", linewidths=1.5, zorder=4)

    labels = [
        (0.29444444444444445, 0.2777777777777778,
         "N=31.6M, M=2, K=22\nEnglish-only", (10, 8)),
        (0.3055555555555556, 0.2688888888888889,
         "N=54.8M, M=1\nBilingual K=20; English-only K=23", (-190, 65)),
        (0.30777777777777776, 0.2644444444444444,
         "N=54.8M, M=1, K=24\nGerman-only", (-180, -76)),
    ]
    for x, y, label, offset in labels:
        ax.annotate(label, (x*100, y*100), xytext=offset, textcoords="offset points",
                    fontsize=9, ha="left", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
                    arrowprops=dict(arrowstyle="-", color="#444444", lw=.8))

    ax.set_xlabel("Belebele English accuracy (%)")
    ax.set_ylabel("Belebele German accuracy (%)")
    ax.set_title("English/German accuracy tradeoff at I = 4.8 GFLOPs/token")
    ax.grid(alpha=.22)
    ax.legend(frameon=False, loc="lower left")
    ax.set_xlim(26.7, 31.5)
    ax.set_ylim(25.3, 29.0)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"frontier.{ext}", dpi=200)
    plt.close(fig)
    print("FRONTIER", [(r["selection"], r["group"], r["N"], r["M"], r["K"],
                       round(r["en_acc"]*100, 3), round(r["de_acc"]*100, 3)) for r in frontier])
    print("OUTPUT", out)


if __name__ == "__main__":
    main()
