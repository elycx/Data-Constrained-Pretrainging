"""Compare the two member losses in the historical U10M fork experiments."""
import csv
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"reproduction/outputs"
DEST = OUT/"private_block_and_cached_prefix"
METHODS = {
    "independent": ("Independent 2 × 16","#576575"),
    "shared": ("Fully shared prefix","#146f99"),
    "first": ("Private first block","#c45135"),
    "last": ("Private last block","#13805f"),
}
TRAIN = re.compile(r"step (\d+)/\d+ \| epoch [\d.]+ \| train loss ([\d.]+)")
PRIVATE = re.compile(r"step=(\d+)/(\d+) seed=(\d+) loss=([\d.]+)")


def historical_train(log, recipe, shared):
    result = {}
    seed = None
    applied = 0
    for line in log.read_text().splitlines():
        if line.startswith("==="):
            matched = re.fullmatch(rf"=== {recipe}_s([01]) ===",line)
            seed = int(matched[1]) if matched else None
            if seed is not None:
                applied += 1
        match = TRAIN.search(line)
        if match and seed is not None:
            member = "prefix" if shared and applied==1 else str(seed)
            result[member,int(match[1])//20] = float(match[2])
    assert len(result) == 32
    return result


def private_train(log):
    result = {}
    for match in PRIVATE.finditer(log.read_text()):
        step,end,seed = map(int,match.groups()[:3])
        member = "prefix" if end == 160 else str(seed)
        result[member,step//20] = float(match[4])
    assert len(result) == 32
    return result


def historical_val(folder):
    result = {}
    with (folder/"runs.csv").open() as handle:
        for row in csv.DictReader(handle):
            info = json.loads((Path(row["path"])/"args.json").read_text())
            for snap in info["snapshots"]:
                result[row["seed"],snap["step"]//20] = snap["val_loss"]
            data = np.memmap(Path(row["path"])/"val_nll.f16",mode="r",dtype=np.float16)
            result[row["seed"],info["R"]] = data[-info["val_tokens"]:].mean(dtype=np.float64)
    return result


def private_val(folder):
    result = {}
    for row in json.loads((folder/"complete.json").read_text())["rows"]:
        data = np.memmap(row["path"],mode="r",dtype=np.float16)
        assert data.size == 9_998_336
        result[str(row["seed"]),20] = data.mean(dtype=np.float64)
    return result


def line(ax, data, member, color, style, marker=None):
    points = sorted((e,y) for (seed,e),y in data.items() if seed == member)
    if points:
        x,y = zip(*points)
        ax.plot(x,y,color=color,ls=style,marker=marker,markersize=4,linewidth=1.7)


def main():
    train = {
        "independent": historical_train(ROOT/"slurm-20413.out","U10M_d6_R16_elr0.4868_wd0.5114",False),
        "shared": historical_train(ROOT/"slurm-22002.out","U10M_d6_R20_elr0.5_wd0.5925",True),
        "first": private_train(ROOT/"slurm-34919.out"),
        "last": private_train(ROOT/"slurm-34920.out"),
    }
    val = {
        "independent": historical_val(OUT/"transfer"),
        "shared": historical_val(OUT/"fork20_shared8/branch"),
        "first": private_val(DEST/"private_first"),
        "last": private_val(DEST/"private_last"),
    }
    fig,axes = plt.subplots(2,2,figsize=(11.2,7.5),layout="constrained")
    whole,delta,heldout,gap = axes.flat
    for method,(label,color) in METHODS.items():
        line(whole,train[method],"prefix",color,"-")
        for member,style,marker in (("0","-","o"),("1","--","s")):
            line(whole,train[method],member,color,style)
            line(heldout,val[method],member,color,style,marker)
            if method in ("first","last"):
                diff = {(s,e):y-train["shared"][s,e] for (s,e),y in train[method].items() if e>8}
                line(delta,diff,member,color,style,marker)
        epochs = sorted(e for (s,e) in train[method] if s=="0" and e>=9)
        gap.plot(epochs,[abs(train[method]["0",e]-train[method]["1",e]) for e in epochs],
                 color=color,marker="o",markersize=3,linewidth=1.5)
    whole.axvline(8,color="#999999",ls=":",linewidth=1)
    whole.set(title="Training curves",ylabel="Epoch-end training step NLL")
    delta.axhline(0,color="#999999",ls=":",linewidth=1)
    delta.set(title="Private blocks vs. full sharing, matched seed",
              ylabel="Change in training NLL",xticks=[9,11,13,15,17,19,20])
    heldout.set(title="Validation curves and final-only measurements",ylabel="Validation NLL")
    gap.set(title="Within-method branch separation",ylabel="Absolute training NLL difference",
            xticks=[9,11,13,15,17,19,20])
    for ax in axes.flat:
        ax.set_xlabel("Epoch within each trajectory")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.22)
    whole.legend(handles=[Line2D([],[],color=c,label=l) for l,c in METHODS.values()],
                 fontsize=8,frameon=False)
    heldout.legend(handles=[Line2D([],[],color="#555555",label="Seed 0"),
                            Line2D([],[],color="#555555",ls="--",label="Seed 1")],
                   fontsize=8,frameon=False)
    fig.suptitle("U=10M · N≈29.9M · Two-member trajectories",fontsize=15)
    for ext in ("png","pdf"):
        fig.savefig(DEST/f"fork_loss_curves.{ext}",dpi=180)
    plt.close(fig)

    with (DEST/"fork_loss_curves.csv").open("w",newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("metric","method","member","epoch","nll"))
        for metric,data in (("last_training_step",train),("validation",val)):
            for method,points in data.items():
                writer.writerows((metric,method,s,e,y) for (s,e),y in sorted(points.items()))
    for method,points in train.items():
        print(method)
        for lo,hi in ((9,10),(11,16),(11,20)):
            if ("0",hi) in points:
                print(lo,hi,"abs_gap",np.mean([abs(points["0",e]-points["1",e]) for e in range(lo,hi+1)]))
        if method in ("first","last"):
            for seed in ("0","1"):
                changes = [points[seed,e]-train["shared"][seed,e] for e in range(11,21)]
                print(seed,"train delta",np.mean(changes),"final val delta",val[method][seed,20]-val["shared"][seed,20])
        print("final train/val",[(points[seed,max(e for s,e in points if s==seed)],val[method][seed,max(e for s,e in val[method] if s==seed)]) for seed in ("0","1")])


if __name__ == "__main__":
    main()
