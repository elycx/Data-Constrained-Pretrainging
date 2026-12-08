"""Compare calibration-weighted forward greedy ensembles on matched fork pools."""
import argparse
import csv
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

import numpy as np

from run import ROOT
from fork_explore import BASE, check_inputs, historical, read, save, train
from fork_snapshot_scaling import K_VALUES, PAIRS, TASKS as REPLAY_TASKS, VAL_TOKENS
from fork_seed_replication import METHODS, label

OUTPUT = BASE/"weighted_greedy_k"
INDEPENDENT = "independent_2x16"
TASKS = (((0,1),"fully_shared"),((0,1),INDEPENDENT),*REPLAY_TASKS)
CAPS = (1,*K_VALUES)
CALIB_TOKENS = 2_097_152


def cached_pool(method):
    pool = []
    for folder in historical("independent" if method==INDEPENDENT else "fork"):
        info = read(folder/"args.json")
        snaps = info["snapshots"]
        arrays = {split:np.memmap(folder/f"{split}_nll.f16",mode="r",dtype=np.float16,
                                  shape=(len(snaps),n))
                  for split,n in (("calib",CALIB_TOKENS),("val",VAL_TOKENS))}
        for i in range(len(snaps)-8,len(snaps)):
            epoch,seed = snaps[i]["step"]//20,info["seed"]
            pool.append(dict(id=f"seed{seed}:epoch{epoch}",seed=seed,epoch=epoch,
                             **{split:a[i] for split,a in arrays.items()}))
    return pool


def replay_pool(seeds,method,root):
    def snapshot_sink(ns,seed,compiled):
        steps = {epoch*ns["steps_per_epoch"]:epoch for epoch in range(13,20)}

        def on_step(step):
            if step not in steps:
                return
            for split in ("calib","val"):
                ns["per_token_nll"](compiled,ns[f"{split}_data"]).numpy().tofile(
                    root/f"seed{seed}_epoch{steps[step]}_{split}.f16")
        return on_step

    train(method,seeds,root,snapshot_sink)
    complete = read(root/method/"complete.json")
    assert complete["optimizer_steps"]==640 and complete["train_tokens"]==314_572_800
    pool = []
    for row in complete["rows"]:
        seed = row["seed"]
        for epoch in range(13,21):
            item = dict(id=f"seed{seed}:epoch{epoch}",seed=seed,epoch=epoch)
            for split in ("calib","val"):
                path = row[split] if epoch==20 else root/f"seed{seed}_epoch{epoch}_{split}.f16"
                item[split] = np.memmap(path,mode="r",dtype=np.float16)
            pool.append(item)
    return pool


def audit(arrays, weights, n):
    assert len(arrays)==len(weights) and all(a.size==n for a in arrays)
    assert all(w>=0 for w in weights) and abs(sum(weights)-1)<1e-10
    terms = [(math.log(w),a) for w,a in zip(weights,arrays,strict=True) if w>0]
    total = 0.
    for start in range(0,n,262144):
        mix = np.full(min(262144,n-start),-np.inf)
        for logw,a in terms:
            np.logaddexp(mix,logw-a[start:start+len(mix)].astype(np.float64),out=mix)
        assert np.isfinite(mix).all()
        total -= mix.sum()
    return float(total/n)


def weighted_path(pool,folder,seeds,method):
    sys.path.insert(0,str(ROOT/"reproduction/cim_high"))
    from cim_select import Fits, SOLVER, greedy

    ids = [p["id"] for p in pool]
    assert len(ids)==len(set(ids))==16
    data = np.stack([-p["calib"].astype(np.float64) for p in pool])
    fits = Fits(data,ids,folder/"fits")
    path,trace = greedy(fits,max(CAPS))
    rows = []
    for cap in CAPS:
        chosen = min(path[:cap],key=lambda p:p["loss"])
        selected = [pool[i] for i in chosen["subset"]]
        w = chosen["weights"]
        ca = audit([p["calib"] for p in selected],w,CALIB_TOKENS)
        va = audit([p["val"] for p in selected],w,VAL_TOKENS)
        assert abs(ca-chosen["loss"])<1e-8
        rows.append(dict(seed_pair=label(seeds),method=method,k_cap=cap,
                         k_active=sum(x>0 for x in w),calibration_nll=ca,validation_nll=va,
                         selected=[dict(seed=p["seed"],epoch=p["epoch"],weight=x)
                                   for p,x in zip(selected,w,strict=True) if x>0]))
    return dict(rows=rows,path=path,trace=trace,candidates=ids,solver=SOLVER)


def run_task(index):
    seeds,method = TASKS[index]
    destination = OUTPUT/f"{label(seeds)}_{method}.json"
    if destination.exists():
        return
    scratch = os.environ.get("SLURM_TMPDIR") or "/tmp"
    with tempfile.TemporaryDirectory(prefix="xcyle-fork-weighted-",dir=scratch) as td:
        root = Path(td)
        if index < 2:
            pool = cached_pool(method)
        else:
            check_inputs()
            pool = replay_pool(seeds,method,root)
        result = weighted_path(pool,root,seeds,method)
        save(destination,result)
    print("WEIGHTED_GREEDY_COMPLETE",[(r["k_cap"],r["k_active"],r["validation_nll"])
                                    for r in result["rows"]],flush=True)


def summarize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = [read(OUTPUT/f"{label(seeds)}_{method}.json") for seeds,method in TASKS]
    rows = [r for d in results for r in d["rows"]]
    assert len({(r["seed_pair"],r["method"],r["k_cap"]) for r in rows})==len(TASKS)*len(CAPS)
    aggregate = []
    for method in METHODS:
        for k in CAPS:
            values = [r for r in rows if r["method"]==method and r["k_cap"]==k]
            assert len(values)==len(PAIRS)
            aggregate.append(dict(method=method,k_cap=k,n=len(values),
                mean_validation_nll=statistics.mean(r["validation_nll"] for r in values),
                sd_validation_nll=statistics.stdev(r["validation_nll"] for r in values),
                mean_calibration_nll=statistics.mean(r["calibration_nll"] for r in values),
                mean_active_k=statistics.mean(r["k_active"] for r in values)))
    for name,data in (("by_seed_pair",rows),("summary",aggregate)):
        with (OUTPUT/f"{name}.csv").open("w",newline="") as stream:
            fieldnames = [k for k in data[0] if k!="selected"]
            writer = csv.DictWriter(stream,fieldnames=fieldnames,extrasaction="ignore")
            writer.writeheader()
            writer.writerows(data)
    save(OUTPUT/"summary.json",dict(policy="forward greedy with joint simplex refit on calibration",
         pool_size=16,rows=rows,summary=aggregate))

    fig,axes = plt.subplots(1,2,figsize=(11.4,4.4),layout="constrained")
    styles = {"fully_shared":("Fully shared","#146f99"),
              "tail1":("Private last block, alternating","#b2542e"),
              "tail1_balanced":("Private last block, balanced random","#13805f"),
              INDEPENDENT:("Independent 2 × 16","#686476")}
    seed01 = [r for r in rows if r["seed_pair"]==label((0,1))]
    for ax,data,metric in zip(axes,(seed01,aggregate),("validation_nll","mean_validation_nll")):
        for method,(name,color) in styles.items():
            selected = [r for r in data if r["method"]==method]
            if selected:
                ax.plot(CAPS,[r[metric] for r in selected],label=name,color=color,marker="o")
        ax.set(xscale="log",xlabel="Maximum active snapshots, K")
        ax.set_xticks(CAPS,list(map(str,CAPS)))
        ax.minorticks_off()
        ax.grid(axis="y",alpha=.25)
    axes[0].set(title="Seed 0/1, including 0% baseline",ylabel="Validation NLL (nats)")
    axes[1].set(title="Four seed pairs, shared-prefix methods")
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(OUTPUT/"comparison.png",dpi=180)
    plt.close(fig)
    print("WEIGHTED_GREEDY_SUMMARY_COMPLETE",aggregate,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("check","train","summarize"))
    parser.add_argument("--index",type=int,choices=range(len(TASKS)))
    args = parser.parse_args()
    if args.mode=="check":
        for _,method in TASKS[:2]:
            pool = cached_pool(method)
            a,b = pool[7],pool[15]
            value = audit([a["val"],b["val"]],[.5,.5],VAL_TOKENS)
            expected = 4.755543430895665 if method==INDEPENDENT else 4.681803768767983
            assert abs(value-expected)<1e-10
        print("Historical caches and probability audit verified")
        return
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if args.mode=="train":
        run_task(args.index)
    else:
        summarize()


if __name__ == "__main__":
    main()
