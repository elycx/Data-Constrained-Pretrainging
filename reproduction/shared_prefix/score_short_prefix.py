"""Score the short-prefix and branch learning-rate interventions with matched pools."""
import argparse
import csv
import json
from pathlib import Path

from plan import OUT, U
from cim_common import atomic_json
from rescore_matched import RESULTS, evaluate, stratified
from score import catalog


def collect(experiment):
    control_root = RESULTS/f"U{U}/d9"
    control = {p:json.loads((control_root/f"p{p:02d}/matched/scores.json").read_text())
               for p in (0,20)}
    size = control[0][0]["pool"]
    assert all(row["pool"]==size for rows in control.values() for row in rows)
    if experiment=="prefix":
        root = OUT/"p10"
        pool = stratified(catalog(10),size)
        label,p = "10% shared updates",10
    else:
        assert U==20_000_000
        root = OUT/"p20_lr_pulse"
        old = stratified(catalog(20),size)
        updated = json.loads((root/"branch1/complete.json").read_text())["snapshots"]
        by_row = {r["row"]:r for r in updated}
        pool = [dict(by_row[r["row"]],id=r["id"]) if r["id"].startswith("branch1:") else r
                for r in old]
        for r in pool:
            for split in ("calib","val"):
                assert Path(r[split]["path"]).stat().st_size == r[split]["tokens"]*4
        label,p = "20% + branch 1 LR pulse",20
    atomic_json(root/"matched_candidates.json",pool)
    scores = evaluate(pool,root/"matched",dict(U=U,depth=9,prefix=p,
                                              comparison=experiment,variant="matched"))
    return root,{"0% shared updates":control[0],"20% shared updates":control[20],label:scores}


def render(root,curves):
    rows = [dict(method=key,**row) for key,curve in curves.items() for row in curve]
    with (root/"comparison.csv").open("w",newline="") as target:
        writer = csv.DictWriter(target,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(10.8,4.5),layout="constrained")
    for (label,curve),color in zip(curves.items(),("#7461A8","#BD632B","#00847E")):
        first = curve[0]["validation_nll"]
        for ax,gain_mode in zip(axes,(False,True)):
            k_values = [row["k"] for row in curve]
            values = [first-row["validation_nll"] if gain_mode else row["validation_nll"]
                      for row in curve]
            ax.plot(k_values,values,"o-",color=color,markersize=3.5,label=label)
            ax.set_xlabel("Executed snapshots k")
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",color="#e5e9ef")
    axes[0].set_ylabel("Validation NLL (nats)")
    axes[1].set_ylabel("NLL gain relative to k=1 (nats)")
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle(f"U{U//10**6}M · N64.8M · C=8e17 · {rows[0]['pool']} matched candidates",
                 fontsize=15,fontweight="bold")
    fig.savefig(root/"comparison.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("experiment",choices=("prefix","pulse"))
    render(*collect(parser.parse_args().experiment))
