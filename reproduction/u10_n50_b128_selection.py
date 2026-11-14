"""Forward greedy only, for U10M/N50M/128 total model-epoch experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from u10_n50_b128 import BASE, CASES, config
from snapshot_selection import FIT, SIZES, Fitter, load_pool, evaluate, atomic_json, self_test
DEST=BASE/'selection'


def worker(case):
    import numpy as np
    import torch
    assert torch.cuda.is_available()
    self_test(torch)
    c=config(case)
    selection_config=dict(budget=128,prefix=c['shared_epochs'],U=c['U'],N=c['N'],
                          runs_csv=str(BASE/case/('single' if c['members']==1 else 'branch')/'runs.csv'))
    folder=DEST/case; folder.mkdir(parents=True,exist_ok=True)
    sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fit_sha=hashlib.sha256(Path(__file__).with_name('snapshot_selection.py').read_bytes()).hexdigest()
    if (folder/'results.json').exists():
        old=json.loads((folder/'results.json').read_text()); assert old['source_sha256']==sha and old['fitter_source_sha256']==fit_sha
        print('Preserving completed selection:',case,flush=True); return
    candidates,maps,inputs=load_pool(selection_config)
    n=len(candidates)
    assert n==c['snapshots_per_member']*c['members']-c['shared_snapshots']
    manifest=dict(case=case,config=selection_config,training_config=c,candidates=candidates,inputs=inputs,
                  fit=FIT,source_sha256=sha,fitter_source_sha256=fit_sha,
                  validation_used_for_selection=False,method='Forward greedy; refit every candidate augmented set')
    atomic_json(folder/'manifest.json',manifest)
    nll=np.stack([maps[i]['calib'] for i in range(n)]).astype(np.float64); shift=nll.min(0)
    prob=torch.from_numpy(np.exp(shift[None,:]-nll)).cuda(); offset=torch.from_numpy(shift).cuda()
    del nll,shift
    fitter=Fitter(prob,offset,torch)
    cache_path=folder/'fit_cache.json'
    if cache_path.exists():
        cache=json.loads(cache_path.read_text()); assert cache['source_sha256']==sha and cache['fitter_source_sha256']==fit_sha
        fitter.cache={tuple(row['subset']):row['fit'] for row in cache['fits']}
    def save():
        atomic_json(cache_path,dict(source_sha256=sha,fitter_source_sha256=fit_sha,fit_config=FIT,
                    fits=[dict(subset=list(s),fit=value) for s,value in sorted(fitter.cache.items())]))
    start=time.monotonic(); trace=[]; chosen={}; current=()
    for size in range(1,max(SIZES)+1):
        options=sorted(tuple(sorted((*current,i))) for i in range(n) if i not in current)
        fits=fitter.fit_many(options)
        ranked=sorted(zip(options,fits),key=lambda x:(x[1]['calibration_nll'],x[0]))
        current,fit=ranked[0]
        trace.append(dict(size=size,chosen=list(current),calibration_nll=fit['calibration_nll'],
                          runner_up_calibration_nll=ranked[1][1]['calibration_nll']))
        if size in SIZES:chosen[size]=current
        save()
    outputs=[]
    for k,subset in sorted(chosen.items()):
        fit=fitter.fit(subset)
        outputs.append(dict(method='greedy',k=k,subset_indices=list(subset),snapshot_ids=[candidates[i]['id'] for i in subset],
                            weights=fit['weights'],calibration_nll=fit['calibration_nll'],
                            validation_nll=evaluate(maps,subset,fit['weights'])))
    report=dict(case=case,config=selection_config,training_config=c,candidate_count=n,fit_config=FIT,
                source_sha256=sha,fitter_source_sha256=fit_sha,selections=outputs,selection_trace=trace,
                elapsed_seconds=time.monotonic()-start,distinct_fits=len(fitter.cache))
    atomic_json(folder/'results.json',report)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',choices=CASES,required=True);a=p.parse_args();worker(a.case)
