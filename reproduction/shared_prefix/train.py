"""Train a common prefix, then continue two branches from the identical optimizer state."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch

from plan import DEPTH, E, OUT, ROOT, U, baseline_run, plan, recipe_schedule, targets_at
from cim_common import DATA, atomic_json, digest
from cim_train import Rows, atomic_torch, evaluate, train as train_single, upstream

STOP = False


def stop(*_):
    global STOP
    STOP = True


def stage(spec, name, seed, initial, deadline, *, run_root=None, lr_pulse=1.0,
          batch_weights=None, batch_ids=None, keep_restart=True,
          training_schedule=None, snapshot_rows=None, warmup_updates=None):
    root = OUT/f"p{spec['fraction']:02d}" if run_root is None else run_root
    folder = root/name
    folder.mkdir(parents=True,exist_ok=True)
    complete = folder/"complete.json"
    if complete.exists():
        if not keep_restart:
            (folder/"state.pt").unlink(missing_ok=True)
        return
    half, ends, batches = recipe_schedule(spec) if training_schedule is None else training_schedule
    snapshot_rows = set(ends if snapshot_rows is None else snapshot_rows)
    prefix = spec["prefix_rows"]
    prefix_updates = next(j for j, (_, end) in enumerate(batches,1) if end==prefix) if prefix else 0
    limit = prefix_updates if name=="prefix" else len(batches)
    q,r = spec["recipe_rows"],spec["recipe_epochs"]
    init_seed = spec.get("initialization_seed",seed)
    torch.manual_seed(init_seed)
    np.random.seed(init_seed)
    random.seed(init_seed)
    ns=upstream(DEPTH,r)
    with torch.device("meta"):
        model=ns["GPT"](ns["GPTConfig"](n_layer=DEPTH,n_head=DEPTH,n_embd=64*DEPTH))
    model.to_empty(device="cuda")
    model.init_weights()
    n=spec["N"]
    elr=3.953e4*U**-1.0141*n**.2735*r**.1199
    wd=107.5*U**-.8702*n**.3978*r**.6600
    optimizer=model.setup_optimizer(elr/wd,wd)
    if init_seed != seed:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
    restart=folder/"state.pt"
    checkpoints = restart if restart.exists() else initial
    completed=0
    snapshots=[]
    if checkpoints is not None:
        state=torch.load(checkpoints,map_location="cuda",weights_only=False)
        assert state["spec"]==spec
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        completed=state["completed"]
        if checkpoints==restart:
            assert state["stage"]==name and state["seed"]==seed
            snapshots=state["snapshots"]
            torch.set_rng_state(state["rng"].cpu())
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        else:
            assert state["stage"]=="prefix" and completed==prefix_updates
            torch.manual_seed(seed)
        del state
    batch=ns["device_batch_size"]
    compiled=torch.compile(model,dynamic=True)
    warmup=max(1,min(200,len(batches)//10)) if warmup_updates is None else warmup_updates
    loader=Rows(seed)
    last_save=time.monotonic()

    def checkpoint():
        atomic_torch(restart,dict(spec=spec,stage=name,seed=seed,completed=completed,
                                  model=model.state_dict(),optimizer=optimizer.state_dict(),
                                  snapshots=snapshots,rng=torch.get_rng_state(),
                                  cuda_rng=torch.cuda.get_rng_state()))

    for i,(start,end) in enumerate(batches[completed:limit],completed):
        if i<warmup:
            lr_factor=wd_factor=(i+1)/warmup
        elif end<=half:
            lr_factor=wd_factor=1.
        else:
            cycle_end=next(j for j in ends if end<=j)
            cycle_index=ends.index(cycle_end)
            cycle_start=ends[cycle_index-1] if cycle_index else half
            phase=(end-cycle_start)/(cycle_end-cycle_start)
            lr_factor=1-.92*phase
            wd_factor=.7+.3*phase
        if lr_pulse != 1.0 and prefix <= start < prefix+E:
            lr_factor *= lr_pulse
            wd_factor /= lr_pulse
        for group in optimizer.param_groups:
            group["lr"]=group["initial_lr"]*lr_factor
            group["weight_decay"]=group["initial_wd"]*wd_factor
        ids=loader.ids(start,end-start) if batch_ids is None else batch_ids[i].tolist()
        valid=sum(min(2048,U-row*2048) for row in ids)
        weights=batch_weights(ids,end) if batch_weights is not None else None
        train_loss=0.
        for at in range(0,len(ids),batch):
            x,y=loader.get(ids[at:at+batch])
            with torch.autocast("cuda",dtype=torch.bfloat16):
                losses=compiled(x,y,reduction="none")
                if weights is not None:
                    losses=losses.reshape(x.shape) * weights[at:at+len(x),None]
                loss=losses.sum()/valid
            loss.backward()
            train_loss+=float(loss.detach())
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Nonfinite loss in {name}, update {i+1}")
        optimizer.step()
        model.zero_grad(set_to_none=True)
        completed=i+1
        if end in snapshot_rows:
            snapshot=dict(row=end,epoch=targets_at(end)/U,update=completed)
            for split in ("calib","val"):
                snapshot[split]=evaluate(compiled,split,batch,folder/f"row{end}_{split}_logp.f32")
            snapshots.append(snapshot)
        if completed%20==0 or end in ends or completed==limit:
            print(f"PROGRESS p{spec['fraction']} {name} {completed}/{limit} row={end} loss={train_loss:.6f}",flush=True)
        now=time.monotonic()
        if now-last_save>150 or end in snapshot_rows or STOP or now>=deadline:
            checkpoint()
            last_save=now
        if STOP or now>=deadline:
            print("SAFE_STOP; restart checkpoint saved",flush=True)
            raise SystemExit(75)
    checkpoint()
    atomic_json(complete,dict(spec=spec,stage=name,seed=seed,updates=completed,
                              rows=batches[completed-1][1],snapshots=snapshots))
    if not keep_restart or (U == 30_000_000 and name != "prefix"):
        restart.unlink(missing_ok=True)
    print(f"COMPLETE p{spec['fraction']} {name}",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("fraction",type=int,choices=(0,10,20,40,60,80,100))
    parser.add_argument("--seed",type=int,choices=(0,1),default=0)
    parser.add_argument("--seconds",type=int,default=10400)
    parser.add_argument("--same-init",action="store_true")
    parser.add_argument("--lr-pulse",action="store_true")
    args=parser.parse_args()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    for split,meta in json.loads((DATA.parent/"data_manifest.json").read_text()).items():
        path=DATA/f"{split}.bin"
        assert path.stat().st_size==meta["tokens"]*2 and digest(path)==meta["sha256"]
    if args.lr_pulse:
        assert not args.same_init and (U,DEPTH,args.fraction,args.seed)==(20_000_000,9,20,1)
        spec=plan(20)
        reference=OUT/"p20/prefix/state.pt"
        assert reference.is_file()
        folder=OUT/"p20_lr_pulse"
        folder.mkdir(parents=True,exist_ok=True)
        sources=(Path(__file__),Path(__file__).with_name("plan.py"),Path(upstream.__code__.co_filename))
        identity=dict(spec=spec,data_seed=1,reference=str(reference),lr_pulse=1.4,
                      pulse_rows=E,nominal_lr_times_wd_preserved=True,
                      code={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
        manifest=folder/"identity.json"
        if manifest.exists():
            assert json.loads(manifest.read_text())==identity
        else:
            atomic_json(manifest,identity)
        signal.signal(signal.SIGTERM,stop)
        stage(spec,"branch1",1,reference,time.monotonic()+args.seconds,run_root=folder,lr_pulse=1.4)
        return
    if args.same_init:
        assert (U,DEPTH,args.fraction,args.seed)==(30_000_000,9,0,1)
        spec=dict(plan(0),initialization_seed=0)
        reference=baseline_run(0,0)[1]
        ref=json.loads(reference.read_text())
        assert ref["rows"]==spec["recipe_rows"]
        assert ref["identity"]["run"]["seed"] in (0,"0")
        assert float(ref["R"])==spec["recipe_epochs"]
        folder=OUT/"same_init"
        folder.mkdir(parents=True,exist_ok=True)
        sources=(Path(__file__),Path(__file__).with_name("plan.py"),Path(upstream.__code__.co_filename))
        identity=dict(spec=spec,data_seed=1,reference=str(reference),
                      code={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
        manifest=folder/"identity.json"
        if manifest.exists():
            assert json.loads(manifest.read_text())==identity
        else:
            atomic_json(manifest,identity)
        signal.signal(signal.SIGTERM,stop)
        stage(spec,"seed1_shuffle",1,None,time.monotonic()+args.seconds,run_root=folder)
        return
    if args.fraction in (0,100):
        assert args.fraction==0 or args.seed==0
        row,manifest=baseline_run(args.fraction,args.seed)
        if not manifest.exists():
            train_single(row,manifest.parent,soft_seconds=args.seconds)
        return
    spec=plan(args.fraction)
    folder=OUT/f"p{args.fraction:02d}"
    folder.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(__file__).with_name("plan.py"),ROOT/"upstream/train.py",
           Path(upstream.__code__.co_filename).resolve()]
    identity={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest=folder/"code.json"
    if manifest.exists():
        assert json.loads(manifest.read_text())==identity
    else:
        atomic_json(manifest,identity)
    deadline=time.monotonic()+args.seconds
    signal.signal(signal.SIGTERM,stop)
    stage(spec,"prefix",0,None,deadline)
    for seed in (0,1):
        stage(spec,f"branch{seed}",seed,folder/"prefix/state.pt",deadline)
    atomic_json(folder/"complete.json",spec)
    if U == 30_000_000:
        (folder/"prefix/state.pt").unlink(missing_ok=True)


if __name__=="__main__":
    main()
