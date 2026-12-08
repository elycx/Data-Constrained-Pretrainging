"""Score deduplicated native pools at six inference caps and at full-pool optimum."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from plan import BUDGETS, MODEL, OUT, baseline, plan
from cim_common import atomic_json
from cim_select import Fits, greedy, mixture_audit


def catalog(percent):
    if percent in (0,100):
        manifests=baseline(percent)
    else:
        target=OUT/f"p{percent:02d}"
        spec=plan(percent)
        assert json.loads((target/"complete.json").read_text())==spec
        manifests=[target/stage/"complete.json" for stage in ("prefix","branch0","branch1")]
    result=[]
    for source in manifests:
        metadata=json.loads(source.read_text())
        for snap in metadata["snapshots"]:
            item=dict(snap,id=f"{source.parent.name}:row{snap['row']}"
                      if "row" in snap else f"{source.parent.name}:{snap['index']}")
            for split in ("calib","val"):
                assert Path(item[split]["path"]).stat().st_size==item[split]["tokens"]*4
            result.append(item)
    assert len({r["id"] for r in result})==len(result)
    assert all(len({r[split]["path"] for r in result})==len(result) for split in ("calib","val"))
    return result


def score(percent):
    folder=OUT/f"p{percent:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    receipt=folder/"scores.json"
    if receipt.exists():
        return
    candidates=catalog(percent)
    logp=np.stack([np.memmap(r["calib"]["path"],dtype=np.float32,mode="r") for r in candidates])
    fits=Fits(logp,[r["id"] for r in candidates],folder/"fits")
    del logp
    count=len(candidates)
    decode=int(MODEL["decode_budget_flops_per_token"])
    caps=[min(i//decode,count) for i in BUDGETS]
    path,trace=greedy(fits,max(k for k in caps if k<count))
    full=fits.fit(list(range(count)))
    atomic_json(folder/"selection.json",dict(candidates=candidates,path=path,trace=trace,full=full))
    result=[]
    audits={}
    for I,cap in zip([*BUDGETS,"inf"],[*caps,count]):
        selected=full if cap==count else min(path[:cap],key=lambda r:r["loss"])
        active=[(j,w) for j,w in zip(selected["subset"],selected["weights"]) if w>0]
        key=tuple(active)
        if key not in audits:
            j,w=zip(*active)
            ca=mixture_audit(candidates,j,w,"calib")["nll"]
            assert abs(ca-selected["loss"])<1e-8
            audits[key]=(ca,mixture_audit(candidates,j,w,"val")["nll"])
        ca,va=audits[key]
        row=dict(prefix_percent=percent,M=1 if percent==100 else 2,
                 I=I,k_cap=cap,k=len(active),pool=count,calibration_nll=ca,validation_nll=va,
                 actual_inference_flops=len(active)*decode)
        result.append(row)
        print("SCORED",row,flush=True)
    atomic_json(receipt,result)


def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows=[]
    for percent in (0,20,40,60,80,100):
        rows.extend(json.loads((OUT/f"p{percent:02d}/scores.json").read_text()))
    with (OUT/"comparison.csv").open("w",newline="") as dst:
        writer=csv.DictWriter(dst,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    winners=[]
    fig,axes=plt.subplots(2,4,figsize=(13,6.7),sharey=True,layout="constrained")
    for ax,I in zip(axes.flat,[*BUDGETS,"inf"]):
        values=[r for r in rows if r["I"]==I]
        forks=[r for r in values if r["M"]==2]
        single=next(r for r in values if r["M"]==1)
        winner=min(values,key=lambda r:r["calibration_nll"])
        fork=min(forks,key=lambda r:r["calibration_nll"])
        winners.append(dict(I=I,best=winner,best_M2=fork,baseline_M1=single))
        ax.plot([r["prefix_percent"] for r in forks],[r["validation_nll"] for r in forks],"o-",color="#00847e")
        ax.scatter([100],[single["validation_nll"]],marker="s",color="#bc672c",label="M=1")
        ax.set(title="No inference cap" if I=="inf" else f"I = {I/1e9:g} GFLOPs/token",
               xticks=[0,20,40,60,80,100])
        ax.grid(axis="y",color="#e2e8ee")
    axes.flat[-1].axis("off")
    axes.flat[0].legend(frameon=False)
    fig.supxlabel("Shared prefix (% of total training budget)")
    fig.supylabel("Validation NLL (nats)")
    fig.suptitle("U20M · N64.8M · C=8e17 · shared-prefix allocation",fontsize=17)
    fig.savefig(OUT/"prefix_budget_curves.pdf")
    fig.savefig(OUT/"prefix_budget_curves.png",dpi=165)
    plt.close(fig)
    atomic_json(OUT/"winners.json",winners)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task")
    target=p.parse_args().task
    if target=="report":
        summarize()
    else:
        score(int(target))
