"""Compare model sizes, trajectory counts, and fork points at each inference cap."""
import csv
import json

from plan import BUDGETS, JOINT_OUT, MODELS, U, output_for_depth
from cim_common import atomic_json

DEPTHS = (7, 9, 11)
FRACTIONS = (0, 20, 40, 60, 80, 100)
INFERENCE = (*BUDGETS, "inf")


def collect():
    rows = []
    for depth in DEPTHS:
        model = next(row for row in MODELS if int(row["depth"]) == depth)
        n = int(model["N_paper"])
        root = output_for_depth(depth)
        for fraction in FRACTIONS:
            source = root/f"p{fraction:02d}"/"scores.json"
            scores = json.loads(source.read_text())
            assert tuple(row["I"] for row in scores) == INFERENCE
            for row in scores:
                assert row["prefix_percent"] == fraction
                assert row["M"] == (1 if fraction == 100 else 2)
                assert row["k"] <= row["k_cap"] <= row["pool"]
                assert row["I"] == "inf" or row["actual_inference_flops"] <= row["I"]
                rows.append(dict(N=n,depth=depth,**row))
    assert len(rows) == len(DEPTHS)*len(FRACTIONS)*len(INFERENCE)
    return rows


def write_results(rows):
    with (JOINT_OUT/"comparison.csv").open("w",newline="") as destination:
        writer = csv.DictWriter(destination,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    winners = []
    for inference in INFERENCE:
        candidates = [row for row in rows if row["I"] == inference]
        def select(eligible):
            return min(eligible,key=lambda row: row["calibration_nll"])
        winners.append(dict(I=inference,best=select(candidates),
                            best_single=select(row for row in candidates if row["M"] == 1),
                            best_independent=select(row for row in candidates if row["prefix_percent"] == 0),
                            best_shared=select(row for row in candidates if 0 < row["prefix_percent"] < 100),
                            validation_oracle=min(candidates,key=lambda row: row["validation_nll"])))
    atomic_json(JOINT_OUT/"winners.json",winners)
    return winners


def plot(rows,winners):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes = plt.subplots(2,4,figsize=(15,7.6),layout="constrained")
    annotations = []
    for ax,winner in zip(axes.flat,winners):
        inference = winner["I"]
        panel = []
        for depth,color in zip(DEPTHS,("#684D92","#00847E","#C16327")):
            curve = [row for row in rows if row["I"] == inference and row["depth"] == depth]
            panel.extend((row, color) for row in curve)
            subset = [row for row in curve if row["M"] == 2]
            ax.plot([row["prefix_percent"] for row in subset],
                    [row["validation_nll"] for row in subset],
                    "o-",markersize=3.5,color=color,label=f"N={curve[0]['N']/1e6:.1f}M")
            single = next(row for row in curve if row["M"] == 1)
            ax.scatter(100,single["validation_nll"],marker="s",color=color)
        selected = winner["best"]
        ax.scatter(selected["prefix_percent"],selected["validation_nll"],
                   s=110,facecolors="none",edgecolors="#253847",lw=1.3,zorder=5)
        ax.set(title="No inference cap" if inference=="inf" else f"I = {inference/1e9:g} GFLOPs/token",
               xticks=FRACTIONS,xlim=(-7,117))
        ax.margins(y=.12)
        annotations.append((ax,panel))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#e5ebed")
    legend = axes.flat[-1]
    legend.axis("off")
    handles,labels = axes.flat[0].get_legend_handles_labels()
    legend.legend(handles,labels,loc="upper left",frameon=False)
    legend.text(.06,.47,"Squares: M=1 baseline\nRing: calibration-selected winner\nNumbers: executed snapshots (k)\nY-axis ranges vary by panel",
                transform=legend.transAxes,va="top",fontsize=9)
    fig.supxlabel("Shared prefix (% of total training compute)")
    fig.supylabel("Validation NLL (nats)")
    fig.suptitle(f"U={U/1e6:g}M · C=8e17 · model size, trajectory count, and shared prefix",
                 fontsize=16,fontweight="bold")
    fig.canvas.draw()
    pixels_per_point = fig.dpi / 72
    for ax,panel in annotations:
        for fraction in FRACTIONS:
            stack = sorted((item for item in panel if item[0]["prefix_percent"] == fraction),
                           key=lambda item:item[0]["validation_nll"])
            previous = float("-inf")
            for row,color in stack:
                xy = (fraction,row["validation_nll"])
                y = ax.transData.transform(xy)[1]/pixels_per_point
                placed = max(y, previous+8)
                shift = placed-y
                ax.annotate(str(row["k"]),xy,xytext=(5,shift),textcoords="offset points",
                            color=color,fontsize=6.5,va="center",
                            arrowprops={"arrowstyle":"-","color":color,"lw":.5}
                            if shift>4 else None)
                previous = placed
    fig.savefig(JOINT_OUT/"joint_prefix_curves.pdf")
    fig.savefig(JOINT_OUT/"joint_prefix_curves.png",dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    rows = collect()
    winners = write_results(rows)
    plot(rows,winners)
    print(f"COMPLETE {len(rows)} scored configurations across {len(winners)} budgets",flush=True)
