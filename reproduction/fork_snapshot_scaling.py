"""Compare fixed, equal-weight snapshot ensembles on the existing fork setting."""
import argparse
import csv
import itertools
import math
import os
from pathlib import Path
import statistics
import tempfile

import numpy as np

from fork_explore import BASE, check_inputs, historical, read, save, train
from fork_seed_replication import METHODS, label

PAIRS = ((0,1),(2,3),(4,5),(6,7))
TASKS = tuple((seeds,method) for seeds,method in itertools.product(PAIRS,METHODS)
              if (seeds,method)!=((0,1),"fully_shared"))
K_VALUES = (2,4,8,16)
OUTPUT = BASE/"snapshot_k_scaling"
VAL_TOKENS = 9_998_336


def nll(arrays):
    assert all(a.size==VAL_TOKENS for a in arrays)
    total = 0.
    for start in range(0,VAL_TOKENS,262144):
        mix = np.full(min(262144,VAL_TOKENS-start),-np.inf)
        for a in arrays:
            np.logaddexp(mix,-a[start:start+len(mix)].astype(np.float64),out=mix)
        assert np.isfinite(mix).all()
        total += (math.log(len(arrays))-mix).sum()
    return float(total/VAL_TOKENS)


def score(seeds, method, snapshots, source):
    assert all(set(snapshots[s]) == set(range(13,21)) for s in seeds)
    measured = []
    for k in K_VALUES:
        epochs = list(range(21-k//2,21))
        score = nll([snapshots[s][e] for s in seeds for e in epochs])
        measured.append(dict(seed_pair=label(seeds),method=method,k=k,epochs_per_branch=epochs,
                             validation_nll=score,source=source))
    return measured


def historical_rows():
    snapshots = {}
    for folder in historical("fork"):
        info = read(folder/"args.json")
        array = np.memmap(folder/"val_nll.f16",mode="r",dtype=np.float16,
                          shape=(len(info["snapshots"]),VAL_TOKENS))
        snapshots[info["seed"]] = {s["step"]//20:array[i] for i,s in enumerate(info["snapshots"])
                                  if 13<=s["step"]//20<=20}
    return score((0,1),"fully_shared",snapshots,"historical caches")


def run_task(index):
    check_inputs()
    seeds,method = TASKS[index]
    path = OUTPUT/f"{label(seeds)}_{method}.json"
    if path.exists():
        return
    scratch = os.environ.get("SLURM_TMPDIR") or "/tmp"
    with tempfile.TemporaryDirectory(prefix="xcyle-fork-k-",dir=scratch) as directory:
        root = Path(directory)

        def snapshot_sink(ns,seed,compiled):
            steps = {epoch*ns["steps_per_epoch"]:epoch for epoch in range(13,20)}
            def on_step(step):
                if step in steps:
                    data = ns["per_token_nll"](compiled,ns["val_data"]).numpy()
                    data.tofile(root/f"seed{seed}_epoch{steps[step]}.f16")
            return on_step

        train(method,seeds,root,snapshot_sink)
        complete = read(root/method/"complete.json")
        assert complete["optimizer_steps"]==640 and complete["train_tokens"]==314_572_800
        snapshots = {}
        for row in complete["rows"]:
            seed = row["seed"]
            snapshots[seed] = {e:np.memmap(root/f"seed{seed}_epoch{e}.f16",mode="r",dtype=np.float16)
                               for e in range(13,20)}
            snapshots[seed][20] = np.memmap(row["val"],mode="r",dtype=np.float16)
        rows = score(seeds,method,snapshots,"matched recipe replay")
        save(path,dict(rows=rows,seeds=seeds,method=method))
        print("SNAPSHOT_K_COMPLETE",rows,flush=True)


def summarize():
    rows = historical_rows()
    for seeds,method in TASKS:
        rows.extend(read(OUTPUT/f"{label(seeds)}_{method}.json")["rows"])
    assert len({(r["seed_pair"],r["method"],r["k"]) for r in rows})==len(rows)==48
    summary = []
    lookup = {(r["seed_pair"],r["method"],r["k"]):r["validation_nll"] for r in rows}
    prior = read(BASE/"four_seed_pairs/summary.json")["by_pair"]
    old_k2 = {(r["seed_pair"],r["method"]):r["ensemble_nll"] for r in prior}
    for method in METHODS:
        for k in K_VALUES:
            values = [lookup[label(seeds),method,k] for seeds in PAIRS]
            delta = [lookup[label(seeds),method,k]-lookup[label(seeds),"fully_shared",k] for seeds in PAIRS]
            gains = [lookup[label(seeds),method,2]-lookup[label(seeds),method,k] for seeds in PAIRS]
            summary.append(dict(method=method,k=k,n=4,mean_validation_nll=statistics.mean(values),
                                sd_validation_nll=statistics.stdev(values),
                                mean_delta_to_shared=statistics.mean(delta),
                                mean_gain_over_k2=statistics.mean(gains)))
    for row in rows:
        row["delta_to_historical_k2"] = (row["validation_nll"]-old_k2[row["seed_pair"],row["method"]]
                                          if row["k"]==2 else None)
    for name,data in (("by_seed_pair",rows),("summary",summary)):
        with (OUTPUT/f"{name}.csv").open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(7.4,4.6),layout="constrained")
    labels = ("Fully shared","Private last block, alternating","Private last block, balanced random")
    for method,text in zip(METHODS,labels,strict=True):
        points = [r for r in summary if r["method"]==method]
        ax.plot(K_VALUES,[r["mean_validation_nll"] for r in points],marker="o",label=text)
    ax.set(xscale="log",xlabel="Snapshots mixed, K",ylabel="Mean validation NLL (nats)",
           title="Fixed N and two branches · Four seed pairs")
    ax.set_xticks(K_VALUES,[str(k) for k in K_VALUES])
    ax.minorticks_off()
    ax.legend(frameon=False)
    ax.grid(axis="y",alpha=.2)
    fig.savefig(OUTPUT/"comparison.png",dpi=180)
    plt.close(fig)
    save(OUTPUT/"summary.json",dict(policy="equal weighting; last K/2 cycle ends per branch",
                                   by_seed_pair=rows,summary=summary))
    print("SNAPSHOT_K_SUMMARY_COMPLETE",summary,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("train","summarize","check"))
    parser.add_argument("--index",type=int,choices=range(len(TASKS)))
    args = parser.parse_args()
    if args.mode=="check":
        result = historical_rows()
        assert abs(result[0]["validation_nll"]-4.681803768767983)<1e-10
        print(result,flush=True)
        return
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if args.mode=="train":
        run_task(args.index)
    else:
        summarize()


if __name__ == "__main__":
    main()
