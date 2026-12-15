"""Train one LR/WD combination and reuse its stable path across suffix lengths."""
import argparse
import fcntl
import gc
import json
import os
import random
import signal
import tempfile
from pathlib import Path

import numpy as np
import torch
from cim_common import L, atomic_json, digest
from cycle_grid import runtime as rt
from cycle30_search.macro_worker import score
from plan import BATCH, DATA, E, OUT, PLAN, U, targets_at


def read(path):
    return json.loads(path.read_text())


def configure_data():
    # Dedicated worker process. The original kernels consume these module-level
    # dimensions for the shuffled rows, last-row padding and loss normalization.
    rt.trainer.DATA, rt.trainer.E, rt.trainer.U = DATA, E, U
    rt.E, rt.U, rt.targets_at = E, U, targets_at


def segment(bundle, start, end, group, warmup_done, branch=False):
    model,opt,compiled,loader = bundle
    for step,a in enumerate(range(start,end,240)):
        if rt.STOP:
            raise SystemExit(75)
        b=min(a+240,end)
        if branch:
            # Interpolate using actual row offsets of the first and last updates.
            fraction=(b-start-240)/(end-start-240)
            lr=group["lr"]*(1-.92*fraction)
            wd=group["wd"]*(.70+.30*fraction)
        else:
            ramp=min(1.,(warmup_done+step+1)/200)
            lr,wd=group["lr"]*ramp,group["wd"]*.85*ramp
        loss=rt.train_step(model,opt,compiled,loader,BATCH,a,b,lr,wd)
    return loss


def train(plan,group,folder,identity,scratch):
    configure_data()
    spec=dict(seed=plan["seed"],depth=plan["arch"]["depth"],N=plan["arch"]["N"],
              wd=plan["base_wd"],lr_multiplier=plan["base_lr_multiplier"],transfer_epochs=plan["transfer_epochs"])
    # build takes its optimizer HP explicitly from spec; U-dependent data are bound above.
    bundle=rt.build(spec,BATCH)
    model,opt,compiled,loader=bundle
    assert len(loader.tokens)==U and loader.ids(E-1,1)==[E-1]
    assert targets_at(E)==U and 0<U-(E-1)*L<=L
    leading=plan["leading"]
    anchors={i for arm in plan["arms"] for i in range(arm["first"],arm["last"]+1)}
    last=max(anchors)
    snaps=[]
    finished=-1
    if rt.restart_pointer(folder):
        state=rt.saved_state(folder)
        assert state["identity"]==identity
        finished,snaps=state["completed"],state["snapshots"]
        rt.restore(state,model,opt)
        del state
    rt.trim_pack(folder,snaps)
    print("START",group,finished,last,os.environ["SLURM_JOB_ID"],flush=True)
    leading_steps=(leading+239)//240
    epoch_steps=(E+239)//240
    for i in range(finished+1,last+1):
        start=0 if i==0 else leading+(i-1)*E
        end=leading+i*E
        updates=0 if i==0 else leading_steps+(i-1)*epoch_steps
        if start<end:
            segment(bundle,start,end,group,updates)
        if i in anchors:
            # Snapshot the entire state before extending this anchor by one epoch.
            file=scratch/"anchor.pt"
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),
                            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                            python_rng=random.getstate(),np_rng=np.random.get_state()),file)
            loss=segment(bundle,end,end+E,group,updates,branch=True)
            snap=dict(anchor=i,anchor_row=end,trained_epochs=(end+E)/E,role="end",train_nll=loss)
            snap.update({s:rt.evaluation(compiled,BATCH,folder,scratch,s) for s in rt.SPLITS})
            state=torch.load(file,map_location="cpu",weights_only=False,mmap=True)
            rt.restore(state,model,opt)
            del state
            file.unlink()
            snaps.append(snap)
        if i%6==0 or i==last:
            rt.save_state(folder,model,opt,identity,i,end,snaps)
        print("TRUNK",i,"of",last,"snapshots",len(snaps),flush=True)
    assert [s["anchor"] for s in snaps]==sorted(anchors)
    atomic_json(folder/"complete.json",dict(identity=identity,snapshots=snaps))


def main(index):
    plan=read(PLAN)
    group=plan["groups"][index]
    assert group["index"]==index
    dest=OUT/group["id"]
    folder=dest/"cycle"
    folder.mkdir(parents=True,exist_ok=True)
    with (dest/"worker.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rt.check_sources(plan)
        assert torch.__version__==plan["torch"]
        for split,info in plan["data"].items():
            assert digest(DATA/f"{split}.bin")==info["sha256"]
        identity=dict(plan=digest(PLAN),group=group["id"])
        if not (folder/"complete.json").exists():
            signal.signal(signal.SIGTERM,rt.request_stop)
            with tempfile.TemporaryDirectory(dir=os.getenv("SLURM_TMPDIR")) as tmp:
                train(plan,group,folder,identity,Path(tmp))
            gc.collect()
            torch.cuda.empty_cache()
        record=read(folder/"complete.json")
        assert record["identity"]==identity
        results=[]
        for arm in plan["arms"]:
            snaps=[s for s in record["snapshots"] if arm["first"]<=s["anchor"]<=arm["last"]]
            assert [s["anchor"] for s in snaps]==list(range(arm["first"],arm["last"]+1))
            tag=f'suffix{round(arm["suffix_fraction"]*100)}'
            fitted=score(snaps,folder,tag,plan["rows"]/E,identity)
            results.append(dict(**group,**arm,validation_nll=fitted["validation_nll"],
                                calibration_nll=fitted["calibration_nll"],actual_flops=plan["actual_flops"]))
        atomic_json(dest/"results.json",dict(identity=identity,results=results,job=os.environ["SLURM_JOB_ID"]))
        # Retire only this study's transient optimizer files once scores are durable.
        for p in (folder/"work").glob("restart_*.pt"):
            with p.open("r+b") as handle:
                handle.truncate(0)
            p.unlink()
        (folder/"work/restart.json").unlink(missing_ok=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("index",type=int,choices=range(9))
    main(parser.parse_args().index)
