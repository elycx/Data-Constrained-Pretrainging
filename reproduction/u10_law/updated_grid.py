"""Add D11 runs under the revised grid without changing identities of any running jobs."""
import argparse
import os
import json
from pathlib import Path

import dense_search
from experiment import COSTS, ROOT, OUT, BULK, SRC, atomic_json, digest, read


def prepare():
    original = read(OUT/"plan.json")
    grid = [(d,i) for d in range(8,14) for i in (range(9) if d in (9,10,11) else [4])]
    assert len(grid)==30
    kept = [j for j,t in enumerate(original["tasks"]) if (t["depth"],t["group"]) in grid]
    extra = [dict(budget=tag,depth=11,group=i) for i in range(9) if i!=4 for tag in COSTS]
    counts = {tag:sum(len(read(OUT/tag/f"d{d}"/"plan.json")["arms"]) for d,i in grid) for tag in COSTS}
    plan = dict(catalog=digest(OUT/"plan.json"),grid=grid,kept_indices=kept,
                extra_tasks=extra,counts=counts,source={str(f.relative_to(ROOT)):digest(f)
                for f in (Path(__file__),SRC/"updated_run.sh")})
    path = OUT/"updated_grid.json"
    if path.exists(): assert read(path)==json.loads(json.dumps(plan))
    else: atomic_json(path,plan)
    print(counts, "retained new tasks",len(kept),"D11 extra",len(extra),flush=True)


def dispatch(action,index):
    original = read(OUT/"plan.json")
    plan = read(OUT/"updated_grid.json")
    assert plan["catalog"]==digest(OUT/"plan.json")
    for file,sha in {**original["source"],**plan["source"]}.items(): assert digest(ROOT/file)==sha
    t = plan["extra_tasks"][index]
    tag,d,i=t["budget"],t["depth"],t["group"]
    base=OUT/tag/f"d{d}"
    assert digest(base/"plan.json")==original["depth_plans"][f"{tag}/d{d}"]
    p=read(base/"plan.json")
    g=p["groups"][i]
    dest=base/g["id"]
    dest.mkdir(exist_ok=True, parents=True)
    bulk=BULK/tag/f"d{d}"/g["id"]/"cycle"
    bulk.mkdir(exist_ok=True, parents=True)
    cycle=dest/"cycle"
    if not cycle.exists(): cycle.symlink_to(bulk,target_is_directory=True)
    assert cycle.resolve()==bulk
    ident=dict(catalog=digest(OUT/"updated_grid.json"),budget=tag,depth=d,group=i)
    dense_search.study=lambda depth,group:(p,g,dest,cycle,ident)
    print(action,tag,d,i,"job",os.environ["SLURM_JOB_ID"],flush=True)
    (dense_search.train if action=="train" else dense_search.evaluate)(d,i)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["prepare","train","score"])
    parser.add_argument("index",type=int,nargs="?")
    args=parser.parse_args()
    if args.action=="prepare": prepare()
    else: dispatch(args.action,args.index)
