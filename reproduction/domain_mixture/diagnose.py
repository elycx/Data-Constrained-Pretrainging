"""Replay from a saved checkpoint to identify the first non-finite forward or gradient."""
import argparse

import numpy as np
import torch

from common import L, OUTPUT, WORK, read, save, schedule, targets_at, tasks
from train import MixedRows, build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index",type=int,required=True)
    args = parser.parse_args()
    g,seed = tasks()[args.index]
    root = WORK/"runs"/g["id"]/f"seed{seed}"
    model,opt,_,_ = build_model(g,seed)
    state = torch.load(root/"restart.pt",map_location="cuda",weights_only=False)
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    completed = state["completed"]
    del state
    data = MixedRows(g,seed,read(WORK/"data.json"))
    half,ends,batches = schedule(g["pairs"])
    warmup = min(200,max(1,len(batches)//10))
    compiled = torch.compile(model,dynamic=True)
    print("DIAGNOSIS_REPLAY",g["id"],seed,completed,"general_start",data.offset+targets_at(batches[completed][0]),flush=True)
    bad_weights = [n for n,p in model.named_parameters() if not bool(torch.isfinite(p).all())]
    assert not bad_weights,bad_weights
    for i,(a,b) in enumerate(batches[completed:completed+400],completed):
        if i<warmup:
            lr = wd = (i+1)/warmup
        elif b<=half:
            lr = wd = 1.
        else:
            cycle = next(j for j,end in enumerate(ends) if b<=end)
            prev = ends[cycle-1] if cycle else half
            phase = (b-prev)/(ends[cycle]-prev)
            lr,wd = 1-.92*phase,.7+.3*phase
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"]*lr
            group["weight_decay"] = group["initial_wd"]*wd
        count = (targets_at(b)-targets_at(a))*2
        for start in range(a,b,20):
            x,y = data.get(start,min(start+20,b))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss = compiled(x,y,reduction="none").sum()/count
            if not bool(torch.isfinite(loss)):
                return result(args.index,i,start,seed,data,x,y,"forward",[])
            loss.backward()
            grads = [(n,p.grad) for n,p in model.named_parameters() if p.grad is not None]
            finite = torch.stack([torch.isfinite(t).all() for _,t in grads]).cpu().tolist()
            bad = [name for (name,_),passed in zip(grads,finite,strict=True) if not passed]
            if bad:
                return result(args.index,i,start,seed,data,x,y,"backward",bad)
        opt.step()
        weights = [(n,p) for n,p in model.named_parameters()]
        finite = torch.stack([torch.isfinite(t).all() for _,t in weights]).cpu().tolist()
        bad = [name for (name,_),passed in zip(weights,finite,strict=True) if not passed]
        if bad:
            return result(args.index,i,start,seed,data,x,y,"optimizer",bad)
        model.zero_grad(set_to_none=True)
        if (i+1)%20==0:
            print("REPLAY_PROGRESS",i+1,data.offset+targets_at(b),flush=True)
    print("REPLAY_EXHAUSTED",flush=True)


def result(index,step,start,seed,data,x,y,phase,parameters):
    tok = y.cpu().numpy()
    payload = dict(index=index,step=step+1,seed=seed,phase=phase,
                   general_interval=[data.offset+targets_at(start),data.offset+targets_at(start+len(tok)//2)],
                   bad_parameters=parameters,
                   unique_per_row=[int(np.unique(row[row>=0]).size) for row in tok])
    save(OUTPUT/f"diagnostic_{index}.json",payload)
    print("NONFINITE_LOCATED",payload,flush=True)


if __name__=="__main__":
    main()
