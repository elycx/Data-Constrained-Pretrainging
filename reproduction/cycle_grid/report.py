"""Publish the scoring grid, selections, and validation trajectories."""
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from cim_common import atomic_json, digest
from cycle_start_transfer import read_json
from .plan import DEPTHS, OUT, PEAKS, PLAN, write_csv

COLORS = {100:"#315975",105:"#178475",110:"#bd6634",115:"#76579a"}


def plot_group(axis, group, curves):
    for peak in PEAKS:
        points = curves[(group["name"],peak)]
        axis.plot([x["compute"]/1e18 for x in points],[x["validation_nll"] for x in points],
                  label=f"Peak LR {peak/100:g}×",color=COLORS[peak],lw=1.15)
    for row in group["budgets"][:-1]:
        axis.axvline(row["budget"]/1e18,color="#5a6670",ls="--",lw=.7,alpha=.5)
    axis.set_title(f"d{group['depth']} · C′={group['prefix_flops']/1e18:.3f}e18")
    axis.grid(axis="y",alpha=.22)


def report():
    plan = read_json(PLAN)
    hash_plan = digest(PLAN)
    scores, points, curves = [], [], defaultdict(list)
    for group in plan["groups"]:
        directory = OUT/group["name"]
        assert read_json(directory/"complete.json")["identity"]["plan_sha256"] == hash_plan
        for peak in PEAKS:
            folder = directory/f"peak_{peak}"
            trainfile, scorefile = folder/"complete.json", folder/"scores.json"
            train, score = read_json(trainfile), read_json(scorefile)
            train_hash = digest(trainfile)
            reused = group.get("reused_peaks", {}).get(str(peak))
            expected_plan = reused["plan_sha256"] if reused else hash_plan
            assert train["identity"]["plan_sha256"] == expected_plan and train["identity"]["peak"] == peak
            assert score["train_sha256"] == train_hash
            if reused:
                assert reused["train_sha256"] == train_hash and reused["scores_sha256"] == digest(scorefile)
            assert len(train["snapshots"]) == group["budgets"][-1]["cycles"]
            assert len(score["scores"]) == len(group["budgets"])*len(plan["inference_budgets"])
            for snap in train["snapshots"]:
                row = dict(group=group["name"],depth=group["depth"],N=group["N"],C_prime=group["prefix_flops"],
                           peak=peak/100,cycle=snap["cycle"],epoch=snap["epoch"],compute=snap["row"]*group["row_flops"],
                           validation_nll=snap["val"]["nll"],calibration_nll=snap["calib"]["nll"],
                           last_training_batch_nll=snap["train_nll"])
                points.append(row)
                curves[(group["name"],peak)].append(row)
            for row in score["scores"]:
                assert row["group"] == group["name"] and row["peak"] == peak/100
                assert 0 < row["actual_inference_flops"] <= row["I"] and 0 < row["k"] <= row["candidates"]
                assert row["candidates"] == sum(x["compute"]<=row["actual_train_flops"] for x in curves[(group["name"],peak)])
                scores.append({k:v for k,v in row.items() if k!="members"})
    assert len(scores) == sum(len(g["budgets"]) for g in plan["groups"])*len(PEAKS)*len(plan["inference_budgets"])
    by_budget = defaultdict(list)
    for row in scores:
        by_budget[(row["C"],row["I"])].append(row)
    winner_rows = {"calibration_selected":[], "validation_minima":[]}
    for (C,I), eligible in sorted(by_budget.items()):
        assert len(eligible) == sum(any(b["budget"]==C for b in g["budgets"]) for g in plan["groups"])*len(PEAKS)
        for depth in (None,*DEPTHS):
            candidates = [r for r in eligible if depth is None or r["depth"] == depth]
            for report_name,key in (("calibration_selected","calibration_nll"),("validation_minima","validation_nll")):
                best = min(candidates,key=lambda r:(r[key],r["group"],r["peak"]))
                winner_rows[report_name].append(dict(scope="all" if depth is None else f"d{depth}",**best))
    write_csv(OUT/"scores.csv",scores)
    write_csv(OUT/"curves.csv",points)
    for name, rows in winner_rows.items():
        write_csv(OUT/f"{name}.csv",rows)
    atomic_json(OUT/"summary.json",dict(counts=dict(groups=len(plan["groups"]),trajectories=len(curves),
        scores=len(scores),snapshots=len(points)), selection=plan["selection"],**winner_rows))

    figure_dir = OUT/"curves"
    figure_dir.mkdir(exist_ok=True)
    for group in plan["groups"]:
        fig,axis=plt.subplots(figsize=(8.0,4.4),layout="constrained")
        plot_group(axis,group,curves)
        axis.set(xlabel="Training compute (1e18 FLOPs)",ylabel="Validation NLL")
        axis.legend(frameon=False)
        fig.savefig(figure_dir/f'{group["name"]}.png',dpi=155)
        plt.close(fig)
    cols = len(DEPTHS)
    rows = len(plan["groups"])//cols
    fig,axes=plt.subplots(rows,cols,figsize=(4*cols,3.2*rows),layout="constrained",squeeze=False)
    for axis,group in zip(axes.flat,plan["groups"],strict=True):
        plot_group(axis,group,curves)
    fig.supxlabel("Training compute (1e18 FLOPs)")
    fig.supylabel("Validation NLL")
    fig.suptitle("U20M · One-epoch cycle validation trajectories")
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower right",frameon=False,ncol=3)
    fig.savefig(OUT/"all_curves.png",dpi=150)
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.4,4.8),layout="constrained")
    colors = ("#315975","#178475","#bd6634")[:len(plan["training_budgets"])]
    for C,color in zip(plan["training_budgets"],colors,strict=True):
        for style, key in (("-", "calibration_selected"),("--","validation_minima")):
            rows=[row for row in winner_rows[key] if row["C"]==C and row["scope"]=="all"]
            label=f"C={C/1e18:g}e18" + (" · calibration selected" if style=="-" else " · observed minimum")
            ax.plot([row["I"]/1e9 for row in rows],[row["validation_nll"] for row in rows],color=color,
                    linestyle=style,marker="o" if style=="-" else None,label=label)
    ticks=[i/1e9 for i in plan["inference_budgets"]]
    ax.set_xscale("log",base=2)
    ax.set_xticks(ticks,labels=[f"{i:g}" for i in ticks])
    ax.set(xlabel="Inference budget (GFLOPs/token)",ylabel="Validation NLL")
    ax.grid(axis="y",alpha=.22)
    ax.legend(frameon=False,ncol=2,fontsize=8.4)
    fig.savefig(OUT/"comparison.png",dpi=170)
    plt.close(fig)
    print("COMPLETE_REPORT",len(scores),len(points),flush=True)


if __name__ == "__main__":
    report()
