"""Three snapshot selection methods on the new U20M/N100M training runs."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from u20_n100 import BASE, CASES, config
from snapshot_selection import FIT, SIZES, Fitter, load_pool, evaluate, atomic_json, self_test
DEST=BASE/'selection'


def worker(case):
    import numpy as np
    import torch
    assert torch.cuda.is_available()
    self_test(torch)
    c=config(case)
    selection_config=dict(budget=64,prefix=c['shared_epochs'],U=c['U'],N=c['N'],
                          runs_csv=str(BASE/case/('single' if c['members']==1 else 'branch')/'runs.csv'))
    folder=DEST/case; folder.mkdir(parents=True,exist_ok=True)
    sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fit_sha=hashlib.sha256(Path(__file__).with_name('snapshot_selection.py').read_bytes()).hexdigest()
    if (folder/'results.json').exists():
        old=json.loads((folder/'results.json').read_text()); assert old['source_sha256']==sha and old['fitter_source_sha256']==fit_sha
        print('Preserving completed selection:',case,flush=True); return
    candidates,maps,inputs=load_pool(selection_config)
    manifest=dict(case=case,config=selection_config,training_config=c,candidates=candidates,inputs=inputs,
                  fit=FIT,source_sha256=sha,fitter_source_sha256=fit_sha,
                  validation_used_for_selection=False,
                  restricted_pool_rule='min(n,max(k,floor(n/k^2))) distinct snapshots')
    atomic_json(folder/'manifest.json',manifest)
    n=len(candidates)
    assert n==c['snapshots_per_member']*c['members']-c['shared_snapshots']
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
    def choose(options):
        options=sorted(set(options)); fits=fitter.fit_many(options)
        return min(zip(options,fits),key=lambda x:(x[1]['calibration_nll'],x[0]))
    start=time.monotonic(); trace=[]; chosen={}
    all_indices=tuple(range(n)); full=fitter.fit(all_indices); save()
    ranking=sorted(all_indices,key=lambda i:(-full['weights'][i],i))
    current=()
    for size in range(1,max(SIZES)+1):
        options=[tuple(sorted((*current,i))) for i in all_indices if i not in current]
        current,fit=choose(options)
        trace.append(dict(method='greedy',size=size,chosen=list(current),calibration_nll=fit['calibration_nll']))
        if size in SIZES:chosen[('greedy',size)]=current
        save()
    pool_sizes={}
    for k in SIZES:
        top=tuple(sorted(ranking[:k])); fitter.fit(top); chosen[('full_topk',k)]=top
        pool_size=min(n,max(k,n//(k*k))); pool=tuple(sorted(ranking[:pool_size])); pool_sizes[k]=pool_size
        current=()
        for size in range(1,k+1):
            options=[tuple(sorted((*current,i))) for i in pool if i not in current]
            current,fit=choose(options)
            trace.append(dict(method='full_top_n_over_k2_greedy',target_k=k,size=size,pool=list(pool),chosen=list(current),
                              calibration_nll=fit['calibration_nll']))
        chosen[('full_top_n_over_k2_greedy',k)]=current
        if pool_size==k: assert current==top
        save()
    outputs=[]
    for (method,k),subset in sorted(chosen.items()):
        fit=fitter.fit(subset)
        outputs.append(dict(method=method,k=k,subset_indices=list(subset),snapshot_ids=[candidates[i]['id'] for i in subset],
                            weights=fit['weights'],calibration_nll=fit['calibration_nll'],
                            validation_nll=evaluate(maps,subset,fit['weights']),
                            shortlist_size=pool_sizes[k] if method=='full_top_n_over_k2_greedy' else None))
    report=dict(case=case,config=selection_config,training_config=c,candidate_count=n,fit_config=FIT,
                source_sha256=sha,fitter_source_sha256=fit_sha,selections=outputs,selection_trace=trace,
                full_fit=dict(weights=full['weights'],calibration_nll=full['calibration_nll'],
                              validation_nll=evaluate(maps,all_indices,full['weights'])),
                elapsed_seconds=time.monotonic()-start,distinct_fits=len(fitter.cache))
    atomic_json(folder/'results.json',report)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',choices=CASES,required=True);a=p.parse_args();worker(a.case)
