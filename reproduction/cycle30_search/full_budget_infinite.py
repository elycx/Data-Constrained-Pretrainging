"""Recover the uncapped historical comparison at U=20M, C=3e18."""
from concurrent.futures import ProcessPoolExecutor
import csv
import math
import numpy as np
from cim_fine.cim_select import Fits, atomic_json
from curve_scores import load_array
from design import OUT
from infinite_scores import DEST, read

ARCHIVE=OUT.parent/"u20_c3e18_paper_vs_shared_m2m3"
FOLDER=DEST/"c3e18"


def evaluate(name):
    plan=read(ARCHIVE/"plan.json")
    cfg=plan["cases"][name if name!="shared-m2-105" else "shared-m2"]
    base=ARCHIVE if name!="shared-m2-105" else OUT.parent/"u20_c3e18_shared_m2_peak105"
    points=[]
    for run in cfg["runs"]:
        folder=base/run/"cycle"
        snaps=read(folder/"complete.json")["snapshots"][:cfg["cycles_per_run"]]
        assert [s["cycle"] for s in snaps]==list(range(1,cfg["cycles_per_run"]+1))
        points.extend((folder,s,f'{run}@{s["cycle"]}') for s in snaps)
    ids=[p[2] for p in points]
    fitter=Fits(np.stack([load_array(folder,s,"calib") for folder,s,_ in points]),ids,FOLDER/name/"fit")
    assert fitter.backend=="cpu"
    solution=fitter.fit(list(range(len(points))))
    del fitter
    w=solution["weights"]
    assert math.isclose(sum(w),1,abs_tol=1e-9) and min(w)>=0 and solution["gap"]<=1e-7
    mix=np.zeros(points[0][1]["val"]["tokens"],dtype=np.float64)
    for weight,(folder,s,_) in zip(w,points,strict=True):
        if weight:
            mix+=weight*np.exp(load_array(folder,s,"val"),dtype=np.float64)
    nll=-float(np.log(mix).mean())
    if name=="shared-m2-105":
        with (base/"comparison.csv").open() as f: previous=list(csv.DictReader(f))[-1]
        assert int(previous["inference_budget"])==14400000000
        finite=float(previous["peak105_validation_nll"])
    else:
        ref=read(ARCHIVE/"evaluation"/name/"scores.json")["scores"][-1]
        assert ref["I"]==14400000000 and ref["candidates"]==len(ids)
        assert solution["loss"]<=ref["calibration_nll"]+1e-8
        finite=ref["validation_nll"]
    atomic_json(FOLDER/name/"result.json",dict(case=name,k=len(ids),members=ids,weights=w,
                validation_nll=nll,calibration_nll=solution["loss"],finite=finite))
    print(name,len(ids),finite,nll,flush=True)


if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(evaluate,["paper-m3","paper-m2","shared-m2","shared-m3","shared-m2-105"]))
