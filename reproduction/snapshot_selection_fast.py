"""Two inexpensive candidate-screening variants; reuse the unchanged q0 fitter."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from run import OUT
from snapshot_selection import (DEST as OLD, FIT, SIZES, Fitter, cases, load_pool,
                                evaluate, atomic_json)
DEST=OUT/'snapshot_selection_fast'
SCREEN_COUNT=4


def gain_scores(prob,subset,weights,torch):
    indices=torch.tensor(subset,device=prob.device)
    w=torch.tensor(weights,device=prob.device,dtype=prob.dtype)
    q=w@prob[indices]
    assert torch.isfinite(q).all() and (q>0).all()
    scores=(prob@q.reciprocal())/prob.shape[1]
    assert torch.isfinite(scores).all()
    return scores.cpu().tolist()


def self_test(torch):
    p=torch.tensor([[.9,.9,.1],[.1,.1,.9],[.7,.3,.5]],device='cuda',dtype=torch.float64)
    subset=(0,1); weights=[.4,.6]
    scores=gain_scores(p,subset,weights,torch)
    q=torch.tensor(weights,device='cuda',dtype=torch.float64)@p[:2]
    alpha=1e-7
    for i in range(3):
        derivative=(-(q*(1-alpha)+alpha*p[i]).log().mean()+q.log().mean()).item()/alpha
        assert abs(derivative-(1-scores[i]))<1e-5
    # A per-token common scale cancels out of the ratio score.
    scale=torch.tensor([.2,3.,.01],device='cuda',dtype=torch.float64)
    other=gain_scores(p*scale,subset,weights,torch)
    assert max(abs(a-b) for a,b in zip(scores,other))<1e-12
    print('Gain score tests passed: finite-difference derivative and token-scale invariance.',flush=True)


def worker(case):
    import numpy as np
    import torch
    assert torch.cuda.is_available()
    self_test(torch)
    folder=DEST/case; folder.mkdir(parents=True,exist_ok=True)
    source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fitter_source_sha=hashlib.sha256(Path(__file__).with_name('snapshot_selection.py').read_bytes()).hexdigest()
    if (folder/'results.json').exists():
        old=json.loads((folder/'results.json').read_text())
        assert old['source_sha256']==source_sha and old['fitter_source_sha256']==fitter_source_sha
        print(f'Preserve completed {case}',flush=True); return
    config=cases()[case]
    candidates,maps,inputs=load_pool(config)
    old_manifest=json.loads((OLD/case/'manifest.json').read_text())
    assert old_manifest['candidates']==candidates and old_manifest['inputs']==inputs
    assert old_manifest['source_sha256']==fitter_source_sha and old_manifest['fit']==FIT
    n=len(candidates)
    manifest=dict(case=case,config=config,candidates=candidates,inputs=inputs,fit=FIT,
                  source_sha256=source_sha,fitter_source_sha256=fitter_source_sha,
                  screening_candidates=SCREEN_COUNT,top_pool_multiplier=4,
                  validation_used_for_selection=False,
                  cache_reuse='previous exact subset fits; runtime is incremental, not a cold timing comparison')
    atomic_json(folder/'manifest.json',manifest)
    nll=np.stack([maps[i]['calib'] for i in range(n)]).astype(np.float64)
    shift=nll.min(0)
    prob=torch.from_numpy(np.exp(shift[None,:]-nll)).cuda()
    offset=torch.from_numpy(shift).cuda(); del nll,shift
    fitter=Fitter(prob,offset,torch)
    cache=json.loads((OLD/case/'fit_cache.json').read_text())
    assert cache['source_sha256']==fitter_source_sha and cache['fit_config']==FIT
    fitter.cache={tuple(r['subset']):r['fit'] for r in cache['fits']}
    initial_cache_size=len(fitter.cache)
    trace=[]; chosen={}; costs={}
    start=time.monotonic()
    def select_best(options):
        options=sorted(set(options))
        fits=fitter.fit_many(options)
        return min(zip(options,fits),key=lambda x:(x[1]['calibration_nll'],x[0]))
    all_ids=tuple(range(n))
    # Method A: update conditional gain scores every round; fully refit only top-4 extensions.
    singleton_sets=[(i,) for i in all_ids]
    current,fit=select_best(singleton_sets)
    requested=list(singleton_sets); score_elements=0
    for size in range(2,max(SIZES)+1):
        scores=gain_scores(prob,current,fit['weights'],torch)
        remaining=[i for i in all_ids if i not in current]
        shortlist=sorted(remaining,key=lambda i:(-scores[i],i))[:SCREEN_COUNT]
        options=[tuple(sorted((*current,i))) for i in shortlist]
        requested.extend(options)
        # score computation: q construction plus P @ (1/q), over the full pool.
        score_elements+=n+len(current)
        current,fit=select_best(options)
        chosen[('gain_screen4',size)]=current
        costs[('gain_screen4',size)]=dict(requested_subsets=[list(s) for s in requested],
                                         screening_matrix_elements_per_token=score_elements)
        trace.append(dict(method='gain_screen4',size=size,scores=scores,shortlist=shortlist,
                          chosen=list(current),calibration_nll=fit['calibration_nll']))
    # Method B: each target k has its own top-min(n,4k) pool, then unmodified forward greedy.
    full=fitter.fit(all_ids)
    ranking=sorted(all_ids,key=lambda i:(-full['weights'][i],i))
    for target in SIZES:
        pool=tuple(sorted(ranking[:min(n,4*target)]))
        current=(); requested=[all_ids]
        for size in range(1,target+1):
            options=[tuple(sorted((*current,i))) for i in pool if i not in current]
            requested.extend(options)
            current,fit=select_best(options)
            trace.append(dict(method='full_top4k_greedy',target_k=target,size=size,pool=list(pool),
                              chosen=list(current),calibration_nll=fit['calibration_nll']))
        chosen[('full_top4k_greedy',target)]=current
        costs[('full_top4k_greedy',target)]=dict(requested_subsets=[list(s) for s in requested],
                                               screening_matrix_elements_per_token=0,pool_size=len(pool))
        if len(pool)==n:
            old=json.loads((OLD/case/'results.json').read_text())
            expected=next(r for r in old['selections'] if r['method']=='greedy' and r['k']==target)
            assert list(current)==expected['subset_indices'], 'Full-pool shortcut must reproduce original greedy'
    outputs=[]
    for (method,k),subset in sorted(chosen.items()):
        fit=fitter.fit(subset); cost=costs[(method,k)]
        unique={tuple(s) for s in cost['requested_subsets']}
        cost.update(full_fit_calls=sum(len(s)>1 for s in unique),
                    fit_member_sum=sum(len(s) for s in unique if len(s)>1),
                    singleton_score_rows=sum(len(s)==1 for s in unique))
        cost['matrix_flops_per_token']=4*FIT['steps']*cost['fit_member_sum']+2*cost['screening_matrix_elements_per_token']
        outputs.append(dict(method=method,k=k,subset_indices=list(subset),
                            snapshot_ids=[candidates[i]['id'] for i in subset],weights=fit['weights'],
                            calibration_nll=fit['calibration_nll'],validation_nll=evaluate(maps,subset,fit['weights']),
                            cold_work_proxy=cost))
    report=dict(case=case,config=config,fit_config=FIT,candidate_count=n,
                source_sha256=source_sha,fitter_source_sha256=fitter_source_sha,selections=outputs,
                selection_trace=trace,incremental_elapsed_seconds=time.monotonic()-start,
                new_distinct_fits=len(fitter.cache)-initial_cache_size,
                cold_work_note='Analytical matrix operation proxy; cached execution times are not a fair algorithm timing benchmark')
    atomic_json(folder/'fit_cache.json',dict(source_sha256=source_sha,fitter_source_sha256=fitter_source_sha,
                 fit_config=FIT,fits=[dict(subset=list(s),fit=f) for s,f in sorted(fitter.cache.items())]))
    atomic_json(folder/'results.json',report)
    print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['plan','worker']); p.add_argument('--case',choices=list(cases())); a=p.parse_args()
    if a.stage=='plan':
        DEST.mkdir(parents=True,exist_ok=True)
        plan=dict(cases=cases(),subset_sizes=SIZES,screen_count=SCREEN_COUNT,top_pool_multiplier=4,fit=FIT,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  fitter_source_sha256=hashlib.sha256(Path(__file__).with_name('snapshot_selection.py').read_bytes()).hexdigest())
        for case in cases(): assert (OLD/case/'results.json').exists()
        atomic_json(DEST/'plan.json',plan); print(json.dumps(plan,indent=2)); return
    assert a.case; worker(a.case)

if __name__=='__main__': main()
