"""Re-evaluate saved snapshot pools with controlled pool sizes and inference caps."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from plan import ROOT, U, output_for_depth
from cim_select import Fits, greedy, mixture_audit
from cim_common import atomic_json

DEPTHS = (7, 9, 11)
FRACTIONS = (0, 20, 40, 60, 80, 100)
K_GRID = (1, 2, 3, 4, 8, 16)
RESULTS = ROOT / "reproduction/outputs/shared_prefix_matched_c8e17"


def catalog(depth, prefix):
    path = output_for_depth(depth)/f"p{prefix:02d}"/"selection.json"
    return json.loads(path.read_text())["candidates"]


def stratified(rows, size):
    """Choose one checkpoint per normalized recipe-age bin, with no loss inputs."""
    assert 0 < size <= len(rows)
    last = max(r["epoch"] for r in rows)
    targets = np.linspace(.5,1,size)
    left = list(rows)
    chosen = []
    source_counts = Counter()
    for age in targets:
        row = min(left, key=lambda r: (abs(r["epoch"]/last-age),
                                       source_counts[r["id"].split(":")[0]], r["id"]))
        chosen.append(row)
        source_counts[row["id"].split(":")[0]] += 1
        left.remove(row)
    return sorted(chosen, key=lambda r: (r["epoch"],r["id"]))


def evaluate(candidates, folder, meta):
    receipt = folder/"scores.json"
    if receipt.exists():
        return json.loads(receipt.read_text())
    logp = np.stack([np.memmap(r["calib"]["path"],mode="r",dtype=np.float32)
                     for r in candidates])
    fits = Fits(logp,[r["id"] for r in candidates],folder/"fits")
    del logp
    caps = sorted({k for k in K_GRID if k<=len(candidates)}|{len(candidates)})
    partial = [k for k in caps if k < len(candidates)]
    path,_ = greedy(fits,max(partial)) if partial else ([],[])
    full = fits.fit(list(range(len(candidates))))
    rows = []
    for cap in caps:
        selected = full if cap == len(candidates) else path[cap-1]
        active = [(j,w) for j,w in zip(selected["subset"],selected["weights"]) if w>0]
        jj,ww = zip(*active)
        ca = mixture_audit(candidates,jj,ww,"calib")["nll"]
        va = mixture_audit(candidates,jj,ww,"val")["nll"]
        assert abs(ca-selected["loss"]) < 1e-8
        rows.append(dict(**meta,pool=len(candidates),k_cap=cap,k=len(jj),
                         calibration_nll=ca,validation_nll=va))
    atomic_json(receipt,rows)
    print(f"COMPLETE {meta} pool={len(candidates)}",flush=True)
    return rows


def score(task):
    depth = DEPTHS[task//6]
    prefix = FRACTIONS[task%6]
    family = {p:catalog(depth,p) for p in FRACTIONS}
    original = family[prefix]
    folder = RESULTS/f"U{U}"/f"d{depth}"/f"p{prefix:02d}"
    meta = dict(U=U,depth=depth,prefix=prefix)
    cap = min(map(len,family.values()))
    evaluate(stratified(original,cap),folder/"matched",
             dict(**meta,comparison="matched",variant="all"))
    if prefix in (0,100):
        return
    segments = {which:[r for r in original if r["id"].startswith(which+":")]
                for which in ("prefix","branch0","branch1")}
    a,b,shared = segments["branch0"],segments["branch1"],segments["prefix"]
    count = min(len(a),len(b))
    assert count>=2
    half = count//2
    first, second = stratified(a,2*half), stratified(b,2*half)
    assert [r["row"] for r in first] == [r["row"] for r in second]
    # At each selected checkpoint age, substitute the second branch on alternate slots.
    mixed = first[::2] + second[1::2]
    for label,pool in (("branch0",first),("branch1",second),("both",mixed)):
        evaluate(shared+pool,folder/label,dict(**meta,comparison="branches",variant=label))


def summarize():
    rows = []
    for u in (20_000_000,30_000_000):
        for depth in DEPTHS:
            for prefix in FRACTIONS:
                folder = RESULTS/f"U{u}"/f"d{depth}"/f"p{prefix:02d}"
                variants = ("matched",) if prefix in (0,100) else ("matched","branch0","branch1","both")
                for variant in variants:
                    rows.extend(json.loads((folder/variant/"scores.json").read_text()))
    with (RESULTS/"comparison.csv").open("w",newline="") as target:
        writer = csv.DictWriter(target,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ("39.4M","64.8M","100.8M")
    for mode in ("matched","branches"):
        fig,axes = plt.subplots(2,3,figsize=(11.4,7),layout="constrained")
        for ui,u in enumerate((20_000_000,30_000_000)):
            for j,d in enumerate(DEPTHS):
                ax=axes[ui,j]
                subset=[r for r in rows if r["U"]==u and r["depth"]==d and r["comparison"]==mode]
                for k,color in ((2,"#7461A8"),(4,"#00847E"),(8,"#C5652B"),(16,"#4B76A0")):
                    xs,ys=[],[]
                    for p in FRACTIONS:
                        cells=[r for r in subset if r["prefix"]==p and r["k_cap"]==k and r["k"]==k]
                        if mode=="matched" and cells:
                            xs.append(p);ys.append(cells[0]["validation_nll"])
                        elif mode=="branches" and len(cells)==3:
                            aa={r["variant"]:r for r in cells}
                            single=min((aa["branch0"],aa["branch1"]),key=lambda r:r["calibration_nll"])
                            xs.append(p);ys.append(single["validation_nll"]-aa["both"]["validation_nll"])
                    if xs:
                        ax.plot(xs,ys,"o-",ms=3,color=color,label=f"k={k}")
                if mode=="branches":
                    ax.axhline(0,color=".55",lw=1,ls="--")
                ax.set(title=f"U={u/1e6:g}M · N={names[j]}",xticks=FRACTIONS)
                ax.grid(axis="y",color="#e5e9ef")
                ax.spines[["top","right"]].set_visible(False)
        axes[0,0].legend(frameon=False,ncol=2,fontsize=8)
        fig.suptitle("Equal-sized snapshot pools" if mode=="matched" else "Value of using both branches",
                     fontsize=17,fontweight="bold")
        fig.supxlabel("Shared compute (%) · 100% denotes the single-trajectory baseline")
        fig.supylabel("Validation NLL" if mode=="matched" else "Validation NLL gain over calibration-selected single branch")
        filename = "matched_snapshot_pools.png" if mode=="matched" else "matched_second_branch_gain.png"
        fig.savefig(RESULTS/filename,dpi=175)
        plt.close(fig)
    print(f"COMPLETE {len(rows)} controlled scores",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task")
    task=p.parse_args().task
    if task=="report":
        summarize()
    else:
        score(int(task))
