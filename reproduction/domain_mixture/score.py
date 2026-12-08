"""Joint calibration-weighted greedy selection and held-out two-domain reporting."""
import argparse
import csv
import math
from pathlib import Path
import sys

import numpy as np

from common import CAL, I_GRID, OUTPUT, POOL, ROOT, RUN_STORE, TARGET_DOMAIN, VAL, WORK, grid, read, save


def mixture(arrays,weights,n):
    assert all(len(x)==n for x in arrays) and abs(sum(weights)-1)<1e-9
    final = np.empty(n,dtype=np.float64)
    for a in range(0,n,131072):
        b = min(a+131072,n)
        out = final[a:b]
        out.fill(-np.inf)
        for weights_i,arr in zip(weights,arrays,strict=True):
            if weights_i>0:
                np.logaddexp(out,math.log(weights_i)+arr[a:b].astype(np.float64),out=out)
    assert np.isfinite(final).all()
    return final


def benchmark_scores(logp,bench):
    options = bench["options"]
    starts = np.array([x["offset"] for x in options])
    lengths = np.array([x["n"] for x in options])
    sums = np.add.reduceat(logp,starts)
    scores = sums/lengths
    correct = {name:0 for name in bench["counts"]}
    raw = dict(correct)
    for case in bench["cases"]:
        a,b = case["option_start"],case["option_end"]
        correct[case["task"]] += int(np.argmax(scores[a:b])==case["answer"])
        raw[case["task"]] += int(np.argmax(sums[a:b])==case["answer"])
    result = {name:float(count/bench["counts"][name]) for name,count in correct.items()}
    result["general_accuracy_macro"] = (result["arc_easy"]+result["hellaswag"])/2
    if TARGET_DOMAIN=="math":
        result["math_accuracy_macro"] = (result["elementary_mathematics"]+result["high_school_mathematics"])/2
    result.update({f"{name}_raw":float(count/bench["counts"][name]) for name,count in raw.items()})
    return result


def measure(g,selected,weights,bench):
    result = {}
    for d in ("general",TARGET_DOMAIN):
        for split,n in (("calib",CAL),("val",VAL)):
            key = f"{d}_{split}"
            arrays = [np.memmap(s[key],dtype=np.float16,mode="r") for s in selected]
            result[f"{key}_nll"] = -float(mixture(arrays,weights,n).mean())
    arrays = [np.memmap(s["benchmark"],dtype=np.float16,mode="r") for s in selected]
    result.update(benchmark_scores(mixture(arrays,weights,bench["answer_tokens"]),bench))
    return result


def score(index):
    sys.path.insert(0,str(ROOT/"reproduction/cim_high"))
    from cim_select import Fits, SOLVER, greedy

    g = grid()[index]
    pool, manifests = [],[]
    folder = WORK/"scores"/g["id"]
    dst = OUTPUT/"groups"/f"{g['id']}.json"
    if dst.exists():
        return
    for seed in range(g["M"]):
        d = read(RUN_STORE/g["id"]/f"seed{seed}"/"complete.json")
        assert d["identity"]["group"]==g
        assert d[f"{TARGET_DOMAIN}_tokens"]==d["general_tokens"]==g["tokens_per_source_per_seed"]
        assert len(d["snapshots"])==POOL//g["M"]
        for s in d["snapshots"]:
            pool.append(dict(s,id=f"seed{seed}:step{s['step']}"))
        manifests.append(d["identity"])
    assert len(pool)==POOL and len({s["id"] for s in pool})==POOL
    caps = {i:min(i//g["decode_flops_per_token"],POOL) for i in I_GRID}
    cache = np.stack([np.concatenate([np.memmap(s[f"{domain}_calib"],dtype=np.float16,mode="r")
                                       for domain in ("general",TARGET_DOMAIN)]) for s in pool])
    assert cache.shape==(POOL,2*CAL)
    fits = Fits(cache,[s["id"] for s in pool],folder/"fits")
    del cache
    path,trace = greedy(fits,max(caps.values()))
    benchmark = read(WORK/"benchmark_inputs.json")
    measured = {}
    rows = []
    for budget,cap in caps.items():
        base = dict(group=g["id"],N=g["N"],M=g["M"],I=budget,k_cap=cap,feasible=cap>0,
                    training_flops=g["training_flops"],
                    decode_flops_per_snapshot=g["decode_flops_per_token"],candidate_pool=POOL,
                    **{f"{TARGET_DOMAIN}_repeat_per_trajectory":g["repeat"]})
        if not cap:
            rows.append(base)
            continue
        choice = min(path[:cap],key=lambda item:item["loss"])
        active = [(i,w) for i,w in zip(choice["subset"],choice["weights"],strict=True) if w>0]
        key = tuple(active)
        indices,weights = zip(*active)
        selected = [pool[i] for i in indices]
        if key not in measured:
            measured[key] = measure(g,selected,weights,benchmark)
        metrics = measured[key]
        audit = (metrics["general_calib_nll"]+metrics[f"{TARGET_DOMAIN}_calib_nll"])/2
        assert abs(audit-choice["loss"])<1e-8
        rows.append(dict(**base,**metrics,k=len(weights),actual_decode_flops=len(weights)*g["decode_flops_per_token"],
                         balanced_calib_nll=audit,
                         selected=[dict(id=s["id"],seed=s["seed"],step=s["step"],repeat=s["repeat"],weight=w)
                                   for s,w in zip(selected,weights,strict=True)]))
    save(dst,dict(group=g,rows=rows,path=path,trace=trace,solver=SOLVER,
                  calibration="mean token NLL, equal counts per domain",manifests=manifests))
    print("SCORE_COMPLETE",g["id"],[(r["I"],r.get("general_val_nll"),r.get(f"{TARGET_DOMAIN}_val_nll")) for r in rows],flush=True)


def write(name,rows):
    fields = list(dict.fromkeys(k for row in rows for k in row if k!="selected"))
    with (OUTPUT/name).open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configs = grid()
    groups = [read(OUTPUT/"groups"/f"{g['id']}.json") for g in configs]
    rows = [r for g in groups for r in g["rows"]]
    assert len(rows)==len(configs)*len(I_GRID)
    winners = []
    for budget in I_GRID:
        measured = [r for r in rows if r["I"]==budget and r["feasible"]]
        chosen = min(measured,key=lambda r:r["balanced_calib_nll"])
        winners.append(chosen)
    write("comparison.csv",rows)
    write("calibration_selected.csv",winners)
    save(OUTPUT/"report.json",dict(rows=rows,selected_by_I=winners,
                                   benchmark_counts=read(WORK/"benchmark_inputs.json")["counts"]))
    if TARGET_DOMAIN=="math":
        figures = (("general_val_nll","ClimbMix held-out NLL"),
                   ("math_val_nll","MegaMath held-out NLL"),
                   ("general_accuracy_macro","ARC-Easy / HellaSwag accuracy"),
                   ("math_accuracy_macro","MMLU mathematics accuracy"))
    else:
        figures = (("general_val_nll","ClimbMix held-out NLL"),
                   ("german_val_nll","FineWeb2 German held-out NLL"),
                   ("general_accuracy_macro","ARC-Easy / HellaSwag accuracy"),
                   ("belebele_en","Belebele English accuracy"),
                   ("belebele_de","Belebele German accuracy"))
    fig,axes = plt.subplots(2,2 if TARGET_DOMAIN=="math" else 3,figsize=(12,7.4),layout="constrained")
    colors = dict(zip(sorted({g["N"] for g in configs}),("#096c90","#108365","#b2582b","#7850a2"),strict=True))
    for ax,(metric,title) in zip(axes.flat,figures):
        for g in groups:
            model = g["group"]
            feasible = [r for r in g["rows"] if r["feasible"]]
            ax.plot([r["I"]/1e9 for r in feasible],[r[metric] for r in feasible],marker="o",markersize=3,
                    color=colors[model["N"]],ls="-" if model["M"]==1 else "--",
                    label=f"{model['N']/1e6:.1f}M, M={model['M']}")
        ax.set(title=title,xlabel="Inference budget (GFLOPs/token)",xscale="log")
        ax.grid(axis="y",alpha=.22)
    axes[0,0].legend(frameon=False,fontsize=7,ncol=2)
    for ax in list(axes.flat)[len(figures):]:
        ax.axis("off")
    fig.suptitle(f"50% constrained {TARGET_DOMAIN} · C = 8e17 training FLOPs")
    for ext in ("png","pdf"):
        fig.savefig(OUTPUT/f"comparison.{ext}",dpi=175)
    plt.close(fig)
    print("MIXTURE_REPORT_COMPLETE",len(rows),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("score","report"))
    parser.add_argument("--index",type=int,choices=range(len(grid())))
    args = parser.parse_args()
    if args.mode=="score":
        score(args.index)
    else:
        report()


if __name__=="__main__":
    main()
