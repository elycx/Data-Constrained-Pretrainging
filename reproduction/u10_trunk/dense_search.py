"""One complete stable path and an independently cooled endpoint at every eligible epoch."""
import argparse
import csv
import fcntl
import json
import math
import os
import signal
import tempfile
from pathlib import Path

from cim_common import atomic_json, digest, ROOT
from size_search import folder, get_plan
from plan import E, U, targets_at

OUT=ROOT/"reproduction/outputs/u10_c1e18_stable_trunk_dense"
BULK=Path("/cfs/homes/xcyle/project_artifacts/u10_c1e18_stable_trunk_dense")
DEPTHS=(8,9,10,11,12,13)
FULL=(9,10,12)
CENTER=4


def read(p):
    return json.loads(p.read_text())


def arms(p):
    n=p["whole"]
    result=[]
    for k in range(1,n//2+1):
        total=p["rows"]
        trunk=total-k*E
        first,last=n-2*k+1,n-k
        assert first>=1 and last-first+1==k and p["leading"]+last*E==trunk
        assert trunk>=k*E and (trunk+k*E)*p["arch"]["row_flops"]==p["actual_flops"]
        result.append(dict(k=k,first=first,last=last,trunk_rows=trunk,
                           trunk_epochs=targets_at(trunk)/U,suffix_pct=100*k*E/trunk))
    return result


def prepare():
    grid=[(d,i) for d in DEPTHS for i in (range(9) if d in FULL else [CENTER])]
    assert len(grid)==len(set(grid))==30
    record=dict(grid=grid,reference_plans={str(d):digest(folder(d)/"plan.json") for d in DEPTHS},
                source_sha256={name:digest(Path(__file__).with_name(name)) for name in
                               ("dense_search.py","dense_run.sh","worker.py")},
                rule="K=1,...,floor(Q/(2E)); trunk Q-KE rows, last K consecutive branch anchors, each side branch E rows; every row charged exactly once per recipe.",
                selection="For every tuple take its minimum calibration NLL over all K; then compare tuple minima on calibration. Validation is a separate held-out measure.",
                early="Stable trajectory includes its usual 200-update warmup; even early side branches start at the configured peak.",
                expected=sum(len(arms(get_plan(d))) for d,i in grid))
    path=OUT/"plan.json"
    if path.exists(): assert read(path)==json.loads(json.dumps(record))
    else: atomic_json(path,record)
    print(len(grid),record["expected"],flush=True)


def study(d,i):
    catalog=read(OUT/"plan.json")
    assert [d,i] in catalog["grid"]
    for name,h in catalog["source_sha256"].items(): assert digest(Path(__file__).with_name(name))==h
    p=read(folder(d)/"plan.json")
    assert digest(folder(d)/"plan.json")==catalog["reference_plans"][str(d)]
    group=p["groups"][i]
    dest=OUT/f"d{d}"/group["id"]
    dest.mkdir(exist_ok=True,parents=True)
    bulk=BULK/f"d{d}"/group["id"]/"cycle"
    bulk.mkdir(exist_ok=True,parents=True)
    cycle=dest/"cycle"
    if not cycle.exists(): cycle.symlink_to(bulk,target_is_directory=True)
    assert cycle.resolve()==bulk
    identity=dict(catalog=digest(OUT/"plan.json"),depth=d,group=i)
    return p,group,dest,cycle,identity


def train(d,i):
    import torch
    import worker
    from cycle_grid import runtime as rt
    p,g,dest,cycle,ident=study(d,i)
    with (dest/"run.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (cycle/"complete.json").exists():
            assert read(cycle/"complete.json")["identity"]==ident
            return
        rt.check_sources(p)
        from plan import DATA
        for split,meta in p["data"].items(): assert digest(DATA/f"{split}.bin")==meta["sha256"]
        assert torch.__version__==p["torch"]
        signal.signal(signal.SIGTERM,rt.request_stop)
        with tempfile.TemporaryDirectory(dir=os.getenv("SLURM_TMPDIR")) as tmp:
            worker.train(dict(p,arms=arms(p)),g,cycle,ident,Path(tmp))


def evaluate(d,i):
    import numpy as np
    import torch
    from cycle_grid import runtime as rt
    from cim_fine.cim_select import Fits
    p,g,dest,cycle,ident=study(d,i)
    with (dest/"run.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (dest/"results.json").exists():
            assert read(dest/"results.json")["identity"]==ident
            return
        record=read(cycle/"complete.json")
        assert record["identity"]==ident
        paths=arms(p)
        snaps=record["snapshots"]
        ids=[s["anchor"] for s in snaps]
        assert ids==list(range(paths[-1]["first"],paths[0]["last"]+1))
        at={a:j for j,a in enumerate(ids)}
        fit=Fits(np.stack([rt.read_snapshot(cycle,"calib",s) for s in snaps]),
                 [f'd{d}-{g["id"]}@{n}' for n in ids],dest/"fits")
        assert fit.backend=="cuda"
        W=np.zeros((len(paths),len(snaps)),dtype=np.float64)
        losses=[];gaps=[]
        for row,a in enumerate(paths):
            indexes=[at[j] for j in range(a["first"],a["last"]+1)]
            sol=fit.fit(indexes)
            w=sol["weights"]
            assert len(w)==a["k"] and min(w)>=0 and math.isclose(sum(w),1,abs_tol=1e-10) and sol["gap"]<=1e-7
            W[row,indexes]=w
            losses.append(sol["loss"]);gaps.append(sol["gap"])
            if a["k"]%10==0: print("CALIBRATED",a["k"],"of",len(paths),flush=True)
        del fit
        torch.cuda.empty_cache()
        n=snaps[0]["val"]["tokens"]
        probs=torch.empty((len(snaps),n),device="cuda",dtype=torch.float64)
        for j,s in enumerate(snaps):
            vals=rt.read_snapshot(cycle,"val",s)
            assert math.isclose(-float(vals.mean(dtype=np.float64)),s["val"]["nll"],abs_tol=1e-9)
            probs[j].copy_(torch.from_numpy(vals))
            probs[j].exp_()
        weights=torch.from_numpy(W).to("cuda")
        total=torch.zeros(len(paths),device="cuda",dtype=torch.float64)
        for a in range(0,n,65536):
            total-=(weights@probs[:,a:a+65536]).log().sum(dim=1)
        val=(total/n).tolist()
        assert math.isclose(val[0],snaps[at[paths[0]["first"]]]["val"]["nll"],abs_tol=1e-9)
        rows=[dict(**a,depth=d,N=p["arch"]["N"],lr=g["lr"],wd=g["wd"],actual_flops=p["actual_flops"],
                   calibration_nll=c,validation_nll=v,solver_gap=gap)
              for a,c,v,gap in zip(paths,losses,val,gaps,strict=True)]
        assert all(math.isfinite(r["validation_nll"]) for r in rows)
        atomic_json(dest/"results.json",dict(identity=ident,results=rows,
                    best=min(rows,key=lambda r:(r["calibration_nll"],r["k"])),job=os.environ["SLURM_JOB_ID"]))
        for file in (cycle/"work").glob("restart_*.pt"):
            with file.open("r+b") as h:h.truncate(0)
            file.unlink()
        (cycle/"work/restart.json").unlink(missing_ok=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","train","score"))
    parser.add_argument("depth",type=int,nargs="?")
    parser.add_argument("index",type=int,nargs="?")
    args=parser.parse_args()
    if args.action=="prepare":prepare()
    elif args.action=="train":train(args.depth,args.index)
    else:evaluate(args.depth,args.index)


if __name__=="__main__":main()
