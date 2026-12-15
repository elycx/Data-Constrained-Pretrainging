"""Fixed-prefix comparisons of periodic, stable, and independently cooled snapshots."""
import argparse
import hashlib
import math
import os
import random
import signal
import tempfile
from pathlib import Path

import numpy as np

from design import OUT, factors
from cim_common import E, U, atomic_json, digest
from cim_fine.cim_select import Fits
from cycle_grid import runtime as rt
from cycle_start_transfer import read_json


def lr_wd(cfg, epoch_index, f, stage):
    params = cfg["params"]
    mode = cfg["mode"]
    if stage == "stable":
        return cfg["stable_lr"],cfg["stable_wd"]
    if mode == "two":
        phase = (epoch_index % 2 + f)/2
        lr,_ = factors(params,min(30,epoch_index//2+1),phase)
        _,wd = factors(params,min(30,epoch_index//2+1),f)
        return lr,wd
    return factors(params,min(30,epoch_index+1),f)


def train_epoch(cfg, spec, bundle, data_index, stage):
    model,opt,compiled,loader = bundle
    start = spec["prefix_rows"] + data_index*E
    nll = None
    for offset in range(0,E,240):
        end = min(E, offset+240)
        lr,wd=lr_wd(cfg,data_index,end/E,stage)
        nll=rt.train_step(model,opt,compiled,loader,spec["batch"],start+offset,start+end,lr,wd)
        if rt.STOP:
            raise SystemExit(75)
    return nll


def snapshot(cfg,spec,bundle,folder,scratch,data_epochs,spent,role,nll):
    meta = dict(data_epoch_after_prefix=data_epochs,trained_epochs=spent,role=role,train_nll=nll)
    meta.update({split:rt.evaluation(bundle[2],spec["batch"],folder,scratch,split) for split in rt.SPLITS})
    return meta


def score(snaps,folder,tag,cost,identity):
    dest=folder.parent/"scores"/tag
    path=dest/"result.json"
    if path.exists():
        result=read_json(path)
        assert result["identity"]==identity and result["positions"]==[s["trained_epochs"] for s in snaps]
        return result
    c=np.stack([rt.read_snapshot(folder,"calib",s) for s in snaps])
    fit=Fits(c,[f'{s["role"]}-{s["trained_epochs"]}' for s in snaps],dest/"fit")
    assert fit.backend=="cuda"
    solution=fit.fit(list(range(len(snaps))))
    w=solution["weights"]
    assert min(w)>=0 and math.isclose(sum(w),1,abs_tol=1e-10) and solution["gap"]<=1e-7
    del fit,c
    torch=rt.torch
    mix=torch.zeros(snaps[0]["val"]["tokens"],device="cuda",dtype=torch.float64)
    for s,weight in zip(snaps,w,strict=True):
        vals=rt.read_snapshot(folder,"val",s)
        assert math.isclose(-float(vals.mean(dtype=np.float64)),s["val"]["nll"],abs_tol=1e-9)
        mix.add_(torch.as_tensor(vals,device="cuda",dtype=torch.float64).exp(),alpha=weight)
    nll=float(-mix.log().mean())
    assert math.isfinite(nll)
    result=dict(identity=identity,metric=tag,trained_epochs=cost,k=len(w),positions=[s["trained_epochs"] for s in snaps],
                weights=w,calibration_nll=solution["loss"],validation_nll=nll,solver_gap=solution["gap"])
    atomic_json(path,result)
    print("SCORED",tag,cost,len(w),nll,flush=True)
    return result


def score_views(cfg,snaps,folder,cost,identity):
    results={}
    ends=[s for s in snaps if s["role"]=="end"]
    for cutoff,k in ((30,15),(60,30)):
        if cost < cutoff:
            continue
        pool=[s for s in ends if s["trained_epochs"]<=cutoff]
        assert len(pool)>=k
        # Uniform time-order thinning, always including the latest eligible endpoint.
        selected=[pool[math.ceil(j*len(pool)/k)-1] for j in range(1,k+1)]
        name=f"equal_cost_{cutoff}e_{k}snap"
        results[name]=score(selected,folder,name,cutoff,identity)
    if len(ends)>=30:
        results["first30"]=score(ends[:30],folder,"first30",ends[29]["trained_epochs"],identity)
    trunk=[s for s in snaps if s["role"]=="trunk"]
    if len(trunk)>=30:
        # Only the stable trajectory is required to obtain these anchor predictions.
        results["stable_trunk_only"]=score(trunk[:30],folder,"stable_trunk_only",30,identity)
    return results


def train(cfg,plan,dest,identity):
    torch=rt.torch
    folder=dest/"cycle"
    folder.mkdir(exist_ok=True)
    spec=dict(plan["spec"],seed=cfg["seed"])
    units=cfg["epochs"]//2 if cfg["mode"]=="trunk" else cfg["epochs"]
    bundle=rt.build(spec,spec["batch"])
    model,opt,compiled,loader=bundle
    if rt.restart_pointer(folder):
        state=rt.saved_state(folder)
        assert state["identity"]==identity
        finished=state["completed"]
        snaps=state["snapshots"]
    else:
        prefix=plan["prefix"]
        p=Path(prefix["path"])
        with p.open("rb") as handle:
            assert hashlib.file_digest(handle,"sha256").hexdigest()==prefix["sha256"]
        state=torch.load(p,map_location="cpu",weights_only=False,mmap=True)
        assert state["identity"]==prefix["identity"] and state["completed"]==spec["prefix_updates"] and not state["snapshots"]
        finished,snaps=0,[]
    rt.restore(state,model,opt)
    del state
    rt.trim_pack(folder,snaps)
    print("START",cfg["id"],cfg["mode"],finished,units,flush=True)
    with tempfile.TemporaryDirectory(dir=os.getenv("SLURM_TMPDIR")) as tmp:
        scratch=Path(tmp)
        for n in range(finished,units):
            if cfg["mode"]=="trunk":
                spent=2*n+1
                loss=train_epoch(cfg,spec,bundle,n,"stable")
                snaps.append(snapshot(cfg,spec,bundle,folder,scratch,n+1,spent,"trunk",loss))
                # Persist to node-local scratch before each independent one-epoch decay.
                tmp_state=scratch/"trunk.pt"
                torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state_all(),np_rng=np.random.get_state(),python_rng=random.getstate()),tmp_state)
                loss=train_epoch(cfg,spec,bundle,n+1,"decay")
                spent+=1
                snaps.append(snapshot(cfg,spec,bundle,folder,scratch,n+2,spent,"end",loss))
                anchor=torch.load(tmp_state,map_location="cpu",weights_only=False,mmap=True)
                rt.restore(anchor,model,opt)
                del anchor
                tmp_state.unlink()
            else:
                spent=n+1
                stage=cfg["pattern"][n%len(cfg["pattern"])]
                loss=train_epoch(cfg,spec,bundle,n,stage)
                take=(cfg["mode"]=="flat" or stage=="decay") and (cfg["mode"]!="two" or spent%2==0)
                if take:
                    snaps.append(snapshot(cfg,spec,bundle,folder,scratch,n+1,spent,"end",loss))
            atomic_json(folder/"progress.json",dict(completed_units=n+1,trained_epochs=spent,eligible=sum(s["role"]=="end" for s in snaps)))
            if n%4==3 or n+1==units or spent==30:
                rt.save_state(folder,model,opt,identity,n+1,spec["prefix_rows"]+(n+1)*E,snaps)
            if spent==30:
                score_views(cfg,snaps,folder,spent,identity)
            print("EPOCH",spent,"of",cfg["epochs"],flush=True)
    atomic_json(folder/"complete.json",dict(identity=identity,snapshots=snaps,epochs=cfg["epochs"]))


def main(trial):
    plan=read_json(OUT/"plan.json")
    design=read_json(OUT/"macro_plan.json")
    dest=OUT/"trials"/trial
    cfg=read_json(dest/"trial.json")
    assert cfg["macro"] and cfg["macro_plan_sha256"]==digest(OUT/"macro_plan.json")
    assert design["base_plan_sha256"]==digest(OUT/"plan.json") and digest(Path(__file__))==design["worker_sha256"]
    rt.check_sources(plan)
    assert rt.torch.__version__==plan["torch"] and cfg["epochs"] in (30,60)
    signal.signal(signal.SIGTERM,rt.request_stop)
    folder=dest/"cycle"
    identity=dict(trial=trial,macro_plan_sha256=cfg["macro_plan_sha256"],trial_sha256=digest(dest/"trial.json"))
    if not (folder/"complete.json").exists():
        train(cfg,plan,dest,identity)
    record=read_json(folder/"complete.json")
    assert record["identity"]==identity and record["epochs"]==cfg["epochs"]
    results=score_views(cfg,record["snapshots"],folder,record["epochs"],identity)
    atomic_json(dest/"macro_result.json",dict(**cfg,scores=results,job=os.environ["SLURM_JOB_ID"]))
    for file in (folder/"work").glob("restart_*.pt"):
        with file.open("r+b") as handle:
            handle.truncate(0)
        file.unlink()
    (folder/"work/restart.json").unlink(missing_ok=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("trial")
    main(parser.parse_args().trial)
