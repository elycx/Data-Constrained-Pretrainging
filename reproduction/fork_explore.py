"""Fixed-budget shared-prefix exploration and calibration-selected seed confirmation."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import time

import numpy as np

from prefix_freeze_experiments import (
    BASE as PREVIOUS, FORK, OUT, PrivateBlock, checkpoint, check_inputs, historical,
    load_recipe, make_model, optimize, read, restore, save,
)

BASE = OUT/"fork_diversity_exploration"
VARIANTS = {
    "tail1": dict(blocks=(5,)),
    "tail2": dict(blocks=(4,5)),
    "tail3": dict(blocks=(3,4,5)),
    "tail1_balanced": dict(blocks=(5,),balanced=True),
    "reverse_steps": dict(reverse=True),
    "tail1_reverse_steps": dict(blocks=(5,),reverse=True),
    "tail1_fork_perturb": dict(perturb=True),
}
DEV_SEEDS = (0,1)
CONFIRM_SEEDS = (2,3)
PERTURB_RMS = .05


def routes(steps_per_epoch):
    rng = np.random.default_rng(20261126)
    return [x for _ in range(8) for x in
            rng.permutation(np.repeat([0,1],steps_per_epoch//2)).tolist()]


def perturb_last(model, side, prefix_seed):
    """Apply a fixed antithetic perturbation scaled per weight matrix."""
    import torch

    rng = torch.Generator(device="cuda").manual_seed(662609+prefix_seed)
    with torch.no_grad():
        for weight in model.transformer.h[-1].parameters():
            noise = torch.randn(weight.shape,generator=rng,device=weight.device,dtype=weight.dtype)
            scale = weight.float().square().mean().sqrt()/noise.float().square().mean().sqrt()
            weight.add_(noise*scale,alpha=PERTURB_RMS*(1 if side==0 else -1))


def train(variant, seeds, root, snapshot_sink=None):
    import torch

    settings = VARIANTS.get(variant,{})
    folder = root/variant
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = folder/"complete.json"
        if manifest.exists():
            return
        ns = load_recipe("fork")
        start = 8*ns["steps_per_epoch"]
        end = ns["total_steps"]
        first,second = seeds
        blocks = settings.get("blocks",())
        shared_original = not blocks and seeds == DEV_SEEDS
        prefix_seconds = None
        if shared_original:
            states = [FORK/"shared_epoch8.pt"]*2
        else:
            states = [folder/"prefix_A.pt",folder/"prefix_B.pt"] if blocks else [folder/"prefix_shared.pt"]*2
            if not all(p.exists() for p in states):
                model,opt = make_model(ns,first)
                bank = None
                if blocks:
                    alternate,_ = make_model(ns,second)
                    selected = lambda m: torch.nn.ModuleList(m.transformer.h[i] for i in blocks)
                    bank = PrivateBlock(selected(model),selected(alternate),opt)
                    del alternate, _
                route = routes(ns["steps_per_epoch"]) if settings.get("balanced") else None
                prefix_seconds = optimize(ns,model,opt,first,0,start,torch.compile(model,dynamic=False),
                                          private=bank,private_route=route)
                for side,path in enumerate(dict.fromkeys(states)):
                    if bank is not None:
                        bank.select(side)
                    checkpoint(path,model,opt,start)
                del model,opt,bank

        rows = []
        for side,(seed,initial) in enumerate(zip(seeds,states,strict=True)):
            destination = folder/f"seed{seed}.json"
            if destination.exists():
                rows.append(read(destination))
                continue
            model,opt = make_model(ns,seed)
            restore(initial,model,opt,start)
            torch.manual_seed(seed)
            if settings.get("perturb"):
                perturb_last(model,side,first)
            reverse = bool(settings.get("reverse") and side==1)
            data_seed = first if settings.get("reverse") else seed
            compiled = torch.compile(model,dynamic=False)
            on_step = None if snapshot_sink is None else snapshot_sink(ns,seed,compiled)
            elapsed = optimize(ns,model,opt,data_seed,start,end,compiled,reverse_steps=reverse,
                               on_step=on_step)
            row = dict(seed=seed,data_seed=data_seed,reverse_steps=reverse,training_seconds=elapsed)
            for split in ("calib","val"):
                path = folder/f"seed{seed}_{split}_nll.f16"
                ns["per_token_nll"](compiled,ns[f"{split}_data"]).numpy().tofile(path)
                row[split] = str(path)
            save(destination,row)
            rows.append(row)
            del model,opt,compiled
        save(manifest,dict(variant=variant,seeds=seeds,settings=settings,rows=rows,
                           prefix_seconds=prefix_seconds,shared_original=shared_original,
                           perturbed_weight_rms=PERTURB_RMS if settings.get("perturb") else None,
                           optimizer_steps=2*end-start,train_tokens=(2*end-start)*ns["TOKENS_PER_STEP"]))
        if not shared_original:
            for state in set(states):
                state.unlink(missing_ok=True)


def pair(entries):
    arrays = [np.memmap(path,mode="r",dtype=np.float16)[offset:] for path,offset in entries]
    assert len(arrays)==2 and arrays[0].size==arrays[1].size
    n = arrays[0].size
    totals = np.zeros(7)
    for start in range(0,n,262144):
        a,b = (x[start:start+262144].astype(np.float64) for x in arrays)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        totals += [a.sum(),b.sum(),(a*a).sum(),(b*b).sum(),(a*b).sum(),
                   (np.log(2)-np.logaddexp(-a,-b)).sum(),np.abs(a-b).sum()]
    a,b,aa,bb,ab,mix,mad = totals/n
    return dict(member_a_nll=a,member_b_nll=b,mean_member_nll=(a+b)/2,ensemble_nll=mix,
                ensemble_gain=(a+b)/2-mix,
                token_nll_correlation=(ab-a*b)/np.sqrt((aa-a*a)*(bb-b*b)),
                token_nll_mean_absolute_gap=mad)


def score_run(root, variant):
    d = read(root/variant/"complete.json")
    assert d["train_tokens"] == 314_572_800 and d["optimizer_steps"] == 640
    return {split:pair([(r[split],0) for r in d["rows"]]) for split in ("calib","val")}


def legacy_shared():
    return {split:pair([
        (path/f"{split}_nll.f16",(len(info["snapshots"])-1)*info[f"{split}_tokens"])
        for path in historical("fork") for info in [read(path/"args.json")]])
        for split in ("calib","val")}


def comparison(stage, scores):
    rows = []
    for variant,metrics in scores.items():
        row = dict(method=variant)
        for split,values in metrics.items():
            row.update({f"{split}_{key}":v for key,v in values.items()})
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (BASE/f"{stage}.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(stage,json.dumps(rows),flush=True)


def screen():
    results = {"fully_shared_historical":legacy_shared()}
    for variant in VARIANTS:
        results[variant] = score_run(BASE/"screen",variant)
    old = read(PREVIOUS/"private_last"/"complete.json")
    results["tail1_historical"] = {"val":pair([(r["path"],0) for r in old["rows"]])}
    winner = min(VARIANTS,key=lambda m:results[m]["calib"]["ensemble_nll"])
    comparison("screen_results",results)
    save(BASE/"selection.json",dict(winner=winner,
         selection="minimum ensemble calibration NLL among seven screened interventions",
         results=results))


def confirm():
    winner = read(BASE/"selection.json")["winner"]
    methods = tuple(dict.fromkeys(("fully_shared","tail1",winner)))
    for method in methods:
        train(method,CONFIRM_SEEDS,BASE/"confirm")
    scores = {method:score_run(BASE/"confirm",method) for method in methods}
    comparison("confirmation_results",scores)
    save(BASE/"confirmation_results.json",dict(winner=winner,seeds=CONFIRM_SEEDS,results=scores))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("check","train","screen","confirm"))
    parser.add_argument("--index",type=int)
    args = parser.parse_args()
    if args.mode in ("check","train","confirm"):
        check_inputs()
    if args.mode=="check":
        route = routes(20)
        assert len(route)==160 and all(sum(route[a:a+20])==10 for a in range(0,160,20))
        assert all(len(set(v.get("blocks",())))==len(v.get("blocks",())) for v in VARIANTS.values())
        print("Checks passed",list(VARIANTS))
        return
    BASE.mkdir(parents=True,exist_ok=True)
    if args.mode=="train":
        train(tuple(VARIANTS)[args.index],DEV_SEEDS,BASE/"screen")
    elif args.mode=="screen":
        screen()
    else:
        confirm()


if __name__ == "__main__":
    main()
