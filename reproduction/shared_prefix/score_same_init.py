"""Compare one shared initialization with the existing independent and 20% fork pools."""
import csv
import json
from pathlib import Path

from plan import OUT, baseline_run
from cim_common import atomic_json
from rescore_matched import RESULTS, evaluate, stratified


def snapshots(path, name):
    items = []
    for snap in json.loads(path.read_text())["snapshots"]:
        for split in ("calib","val"):
            assert Path(snap[split]["path"]).stat().st_size == snap[split]["tokens"]*4
        items.append(dict(snap,id=f"{name}:row{snap['row']}"))
    return items


def main():
    work = OUT/"same_init"
    matched = RESULTS/"U30000000/d9"
    controls = {}
    for prefix,label in [(0,"Independent initialization"),(20,"20% shared updates")]:
        source = matched/f"p{prefix:02d}/matched/scores.json"
        controls[label] = json.loads(source.read_text())
    size = next(iter(controls.values()))[0]["pool"]
    assert all(row["pool"] == size for curve in controls.values() for row in curve)
    common = snapshots(baseline_run(0,0)[1],"seed0")
    new = snapshots(work/"seed1_shuffle/complete.json","seed1")
    assert [r["row"] for r in common] == [r["row"] for r in new]
    pool = stratified(common+new,size)
    atomic_json(work/"matched_candidates.json",pool)
    controls["Same initialization, no shared updates"] = evaluate(
        pool,work/"matched",dict(U=30_000_000,depth=9,prefix=0,comparison="same_init",variant="all"))
    rows = [dict(method=name,**row) for name,curve in controls.items() for row in curve]
    with (work/"comparison.csv").open("w",newline="") as target:
        writer = csv.DictWriter(target,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.4),layout="constrained")
    for (name,curve),color in zip(controls.items(),("#7461A8","#C5652B","#00847E")):
        first = curve[0]["validation_nll"]
        for ax,relative in zip(axes,(False,True)):
            eligible = [row for row in curve if row["k"] == row["k_cap"]]
            ax.plot([row["k"] for row in eligible],
                    [first-row["validation_nll"] if relative else row["validation_nll"] for row in eligible],
                    "o-",color=color,markersize=4,label=name)
            ax.set_xlabel("Executed snapshots k")
            ax.grid(axis="y",color="#e5e9ef")
            ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Validation NLL (nats)")
    axes[1].set_ylabel("NLL gain relative to k=1 (nats)")
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle(f"U30M · N64.8M · C=8e17 · {size} matched snapshots per pool",fontsize=15)
    fig.savefig(work/"same_init_comparison.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    main()
