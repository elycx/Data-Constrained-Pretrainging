"""Fixed-U training design and entry point for the three-budget scaling study."""
import argparse
import json
import os
from pathlib import Path

from cim_common import ROOT, atomic_json, digest
from dense_search import arms
from size_search import folder
from plan import E, U, targets_at

OUT = ROOT / "reproduction/outputs/u10_trunk_scaling_law"
OLD = ROOT / "reproduction/outputs/u10_c1e18_stable_trunk_dense"
BULK = Path("/cfs/homes/xcyle/project_artifacts/u10_trunk_scaling_law")
COSTS = {"c05":5*10**17,"c10":10**18,"c20":2*10**18}
SRC = Path(__file__).resolve().parent
PARENT = ROOT/"reproduction/u10_trunk"


def read(path):
    return json.loads(path.read_text())


def grid():
    old=read(OLD/"plan.json")
    return sorted((tuple(s) for s in old["grid"]),key=lambda a:(a[1]!=4,a[0],a[1]))


def depth_plan(tag,d):
    p=read(folder(d)/"plan.json")
    cost=COSTS[tag]
    rows=cost//p["arch"]["row_flops"]
    whole,leading=divmod(rows,E)
    epochs=targets_at(rows)/U
    n=p["arch"]["N"]
    elr=3.953e4*U**-1.0141*n**.2735*epochs**.1199
    wd=107.5*U**-.8702*n**.3978*epochs**.6600
    p=dict(p,C=cost,rows=rows,actual_flops=rows*p["arch"]["row_flops"],whole=whole,leading=leading,
           transfer_epochs=epochs,base_elr=elr,base_wd=wd,base_lr_multiplier=elr/wd)
    p["arms"]=arms(p)
    assert 0<=cost-p["actual_flops"]<p["arch"]["row_flops"]
    return p


def prepare():
    old=read(OLD/"plan.json")
    for file,h in old["source_sha256"].items(): assert digest(PARENT/file)==h
    for d,h in old["reference_plans"].items(): assert digest(folder(int(d))/"plan.json")==h
    groups=grid()
    totals={}
    old_results={}
    depths=sorted({d for d,i in groups})
    for tag in COSTS:
        totals[tag]=sum(len(depth_plan(tag,d)["arms"]) for d,i in groups)
        for d in depths:
            path=OUT/tag/f"d{d}"/"plan.json"
            plan=depth_plan(tag,d)
            if path.exists(): assert read(path)==plan
            else: atomic_json(path,plan)
    for d,i in groups:
        p=depth_plan("c10",d)
        path=OLD/f"d{d}"/p["groups"][i]["id"]/"results.json"
        r=read(path)
        assert r["identity"]==dict(catalog=digest(OLD/"plan.json"),depth=d,group=i)
        assert [a["k"] for a in r["results"]]==[a["k"] for a in p["arms"]]
        old_results[str(path.relative_to(OLD))]=digest(path)
    tasks=[dict(budget=tag,depth=d,group=i) for d,i in groups for tag in ("c05","c20")]
    spec=dict(costs=COSTS,grid=groups,tasks=tasks,counts=totals,archived=old_results,
              depth_plans={f"{tag}/d{d}":digest(OUT/tag/f"d{d}"/"plan.json") for tag in COSTS for d in depths},
              source={str(p.relative_to(ROOT)):digest(p) for p in
                      (Path(__file__),SRC/"run.sh",PARENT/"dense_search.py",PARENT/"worker.py",PARENT/"plan.py",
                       ROOT/"reproduction/cim_fine/cim_select.py")},
              selection="Weights, suffixes, and empirical configuration selection use calibration. Validation is held out.",
              support="Compare the same 30 configurations at three budgets. D9/10/12 full 3x3 LR/WD; D8/11/13 center only. I=infinity.",
              seed=0)
    path=OUT/"plan.json"
    if path.exists():assert read(path)==json.loads(json.dumps(spec))
    else:atomic_json(path,spec)
    print(totals,flush=True)


def setup(tag,d,i):
    spec=read(OUT/"plan.json")
    assert [d,i] in spec["grid"] and tag in ("c05","c20")
    for file,h in spec["source"].items(): assert digest(ROOT/file)==h,file
    base=OUT/tag/f"d{d}"
    assert digest(base/"plan.json")==spec["depth_plans"][f"{tag}/d{d}"]
    p=read(base/"plan.json")
    group=p["groups"][i]
    dest=base/group["id"]
    dest.mkdir(exist_ok=True,parents=True)
    bulk=BULK/tag/f"d{d}"/group["id"]/"cycle"
    bulk.mkdir(exist_ok=True,parents=True)
    cycle=dest/"cycle"
    if not cycle.exists(): cycle.symlink_to(bulk,target_is_directory=True)
    assert cycle.resolve()==bulk
    identity=dict(catalog=digest(OUT/"plan.json"),budget=tag,depth=d,group=i)
    return p,group,dest,cycle,identity


def dispatch(action,index):
    import dense_search
    spec=read(OUT/"plan.json")
    t=spec["tasks"][index]
    d,i,tag=t["depth"],t["group"],t["budget"]
    # Reuse the original optimizer, dense endpoint trainer and unrestricted simplex scorer.
    dense_search.study=lambda depth,group:setup(tag,depth,group)
    print(action,tag,d,i,"job",os.environ["SLURM_JOB_ID"],flush=True)
    (dense_search.train if action=="train" else dense_search.evaluate)(d,i)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","train","score"])
    parser.add_argument("index",type=int,nargs="?")
    a=parser.parse_args()
    if a.action=="prepare":prepare()
    else:dispatch(a.action,a.index)
