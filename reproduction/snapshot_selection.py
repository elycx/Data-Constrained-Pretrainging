"""Subset selection with the q0 Eq.2 softmax/AdamW weight fit on cached NLL."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from run import OUT, ROOT

DEST=OUT/'snapshot_selection'
SIZES=(2,3,4)
PAPER='https://arxiv.org/pdf/2606.03938'
FIT=dict(steps=300,lr=0.5,weight_decay=0.0,grad_clip=1.0,betas=[0.9,0.999],eps=1e-8,
         init_std=1e-4,seed=0,dtype='float64',full_calibration=True)

def cases():
    result={}
    for prefix in (0,8,16,20,24,28,32):
        folder=OUT/'transfer' if prefix==0 else OUT/'fork20_shared8/branch' if prefix==8 else OUT/'budget32'/('single32/single' if prefix==32 else f'k{prefix}/branch')
        result[f'b32_p{prefix}']=dict(budget=32,prefix=prefix,runs_csv=str(folder/'runs.csv'))
    for prefix in (32,40,48,56,64):
        folder=OUT/'budget64'/f'k{prefix}'/('single' if prefix==64 else 'branch')
        result[f'b64_p{prefix}']=dict(budget=64,prefix=prefix,runs_csv=str(folder/'runs.csv'))
    return result

def atomic_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data,indent=2)+'\n'); tmp.replace(path)

class Fitter:
    def __init__(self,prob,offset,torch,max_batch=48):
        self.p,self.offset,self.torch=prob,offset,torch
        self.max_batch=max_batch
        self.cache={}
    def fit_many(self,subsets):
        t=self.torch
        keys=[tuple(sorted(s)) for s in subsets]
        missing=sorted(set(keys)-self.cache.keys(),key=lambda s:(len(s),s))
        for size in sorted({len(s) for s in missing}):
            group=[s for s in missing if len(s)==size]
            for start in range(0,len(group),self.max_batch):
                batch=group[start:start+self.max_batch]
                before=time.monotonic()
                if size==1:
                    idx=t.tensor(batch,device=self.p.device)
                    losses=(-self.p[idx].squeeze(1).log()+self.offset).mean(1).cpu().tolist()
                    for key,loss in zip(batch,losses): self.cache[key]=dict(weights=[1.],calibration_nll=loss,steps=0)
                else:
                    idx=t.tensor(batch,device=self.p.device)
                    p=self.p[idx]
                    # Identical deterministic initialization for every same-size fit.
                    g=t.Generator(device='cpu'); g.manual_seed(FIT['seed'])
                    init=t.randn(size,generator=g,dtype=t.float64)*FIT['init_std']
                    beta=init.to(self.p.device).expand(len(batch),-1).clone().requires_grad_()
                    opt=t.optim.AdamW([beta],lr=FIT['lr'],weight_decay=FIT['weight_decay'],
                                      betas=tuple(FIT['betas']),eps=FIT['eps'])
                    for step in range(FIT['steps']):
                        opt.zero_grad(set_to_none=True)
                        w=beta.softmax(-1)
                        q=t.bmm(w.unsqueeze(1),p).squeeze(1)
                        losses=-q.log().mean(1)
                        losses.sum().backward()
                        # Clip independently per fit, rather than across the candidate batch.
                        with t.no_grad():
                            norms=beta.grad.norm(dim=1,keepdim=True)
                            beta.grad.mul_((FIT['grad_clip']/(norms+1e-6)).clamp(max=1.))
                        opt.step()
                    with t.no_grad():
                        w=beta.softmax(-1)
                        losses=(-t.bmm(w.unsqueeze(1),p).squeeze(1).log()+self.offset).mean(1)
                        assert t.isfinite(losses).all() and t.isfinite(w).all()
                        weight_rows=w.cpu().tolist(); loss_rows=losses.cpu().tolist()
                    for key,weights,loss in zip(batch,weight_rows,loss_rows):
                        self.cache[key]=dict(weights=weights,calibration_nll=loss,steps=FIT['steps'])
                    del opt,p,beta,q,w,losses
                print(f'Fit {len(batch)} subsets of size {size}: {time.monotonic()-before:.2f}s',flush=True)
        return [self.cache[key] for key in keys]
    def fit(self,subset): return self.fit_many([subset])[0]

def self_test(torch):
    t=torch
    p=t.tensor([[.9,.9,.1],[.1,.1,.9],[.7,.3,.5]],device='cuda',dtype=t.float64)
    fitter=Fitter(p,t.zeros(3,device='cuda',dtype=t.float64),t)
    results=fitter.fit_many([(0,1),(0,2),(1,2)])
    assert abs(results[0]['weights'][0]-17/24)<1e-5,results[0]
    # Vectorized independent fits must match separately executed fits.
    for subset,result in zip([(0,1),(0,2),(1,2)],results):
        other=Fitter(p,fitter.offset,t).fit(subset)
        assert max(abs(a-b) for a,b in zip(result['weights'],other['weights']))<1e-10
    # Probability mixture, not weighted mean NLL; token shifts do not change weights.
    w=t.tensor(results[0]['weights'],device='cuda',dtype=t.float64)
    expected=-(w@p[:2]).log().mean().item()
    assert abs(results[0]['calibration_nll']-expected)<1e-12
    shifted=Fitter(p*2,t.full((3,),__import__('math').log(2),device='cuda',dtype=t.float64),t).fit((0,1))
    assert abs(shifted['calibration_nll']-expected)<1e-10
    print('Self-tests passed: known optimum, independent batched fits, mixture NLL, token shifts.',flush=True)

def load_pool(config):
    import numpy as np
    records=list(csv.DictReader(Path(config['runs_csv']).open()))
    assert sorted(int(r['seed']) for r in records)==([0] if config['prefix']==config['budget'] else [0,1])
    candidates=[]; grouped={}; maps={}; inputs=[]
    for record in sorted(records,key=lambda r:int(r['seed'])):
        folder=Path(record['path']); info=json.loads((folder/'args.json').read_text())
        count=len(info['snapshots']); assert count==info['R']//2
        arrays={}
        for split in ('calib','val'):
            path=folder/f'{split}_nll.f16'; tokens=info[f'{split}_tokens']
            assert path.stat().st_size==count*tokens*2
            arrays[split]=np.memmap(path,dtype=np.float16,mode='r',shape=(count,tokens))
        inputs.append(dict(args_path=str(folder/'args.json'),args_sha256=hashlib.sha256((folder/'args.json').read_bytes()).hexdigest(),
                           nll_paths={s:str(folder/f'{s}_nll.f16') for s in arrays},
                           nll_sizes={s:(folder/f'{s}_nll.f16').stat().st_size for s in arrays}))
        for i,snapshot in enumerate(info['snapshots']):
            epoch=snapshot['step']//info['steps_per_epoch']; seed=int(record['seed'])
            shared=len(records)==2 and epoch<=config['prefix']
            identity=f'shared:e{epoch}' if shared else f'seed{seed}:e{epoch}'
            alias=dict(seed=seed,epoch=epoch,path=str(folder),snapshot_index=i)
            if identity in grouped:
                j=grouped[identity]
                for split in ('calib','val'):
                    assert np.array_equal(maps[j][split],arrays[split][i]),f'Shared snapshot mismatch: {identity}'
                candidates[j]['aliases'].append(alias)
            else:
                for split in arrays: assert np.isfinite(arrays[split][i]).all()
                grouped[identity]=len(candidates)
                candidates.append(dict(id=identity,epoch=epoch,seed=None if shared else seed,aliases=[alias]))
                maps[len(candidates)-1]={s:arrays[s][i] for s in arrays}
    return candidates,maps,inputs

def evaluate(maps,subset,weights):
    import numpy as np
    n=len(maps[subset[0]]['val']); total=0.
    # Stable log-space mixture, streamed over tokens and selected snapshots.
    for start in range(0,n,262144):
        mixture=np.full(min(262144,n-start),-np.inf,dtype=np.float64)
        for index,weight in zip(subset,weights):
            if weight>0:
                mixture=np.logaddexp(mixture,np.log(weight)-maps[index]['val'][start:start+262144].astype(np.float64))
        assert np.isfinite(mixture).all()
        total-=float(mixture.sum())
    return total/n

def worker(case,max_batch):
    import numpy as np
    import torch
    assert torch.cuda.is_available()
    self_test(torch)
    config=cases()[case]; folder=DEST/case; folder.mkdir(parents=True,exist_ok=True)
    source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if (folder/'results.json').exists():
        old=json.loads((folder/'results.json').read_text())
        assert old['source_sha256']==source_sha and old['fit_config']==FIT
        print(f'Preserve completed {case}',flush=True); return
    candidates,maps,inputs=load_pool(config)
    import platform
    manifest=dict(case=case,config=config,candidates=candidates,inputs=inputs,fit=FIT,
                  source_sha256=source_sha,paper=PAPER,
                  environment=dict(torch=torch.__version__,numpy=np.__version__,python=platform.python_version(),gpu=torch.cuda.get_device_name()),
                  selection='unique snapshots, deduplicate inherited shared prefix',
                  method2='rank by full fit; truncate; refit selected subset',
                  method3='fit current set; remove minimum weight; refit; repeat',
                  validation_used_for_selection=False)
    atomic_json(folder/'manifest.json',manifest)
    n=len(candidates); print(f'{case}: {n} distinct snapshots, {len(maps[0]["calib"])} calibration tokens',flush=True)
    nll=np.stack([maps[i]['calib'] for i in range(n)]).astype(np.float64)
    offsets=nll.min(0)
    prob=torch.from_numpy(np.exp(offsets[None,:]-nll)).cuda()
    offset=torch.from_numpy(offsets).cuda(); del nll,offsets
    fitter=Fitter(prob,offset,torch,max_batch)
    cache_path=folder/'fit_cache.json'
    if cache_path.exists():
        cache=json.loads(cache_path.read_text())
        assert cache['source_sha256']==source_sha and cache['fit_config']==FIT
        fitter.cache={tuple(row['subset']):row['fit'] for row in cache['fits']}
    def save():
        atomic_json(cache_path,dict(source_sha256=source_sha,fit_config=FIT,
                                   fits=[dict(subset=list(key),fit=value) for key,value in sorted(fitter.cache.items())]))
    started=time.monotonic()
    all_indices=tuple(range(n)); full=fitter.fit(all_indices); save()
    chosen={}; trace=[]
    # 1: true forward greedy, refitting every candidate augmented set.
    current=()
    for size in range(1,max(SIZES)+1):
        options=sorted({tuple(sorted((*current,j))) for j in range(n) if j not in current})
        fits=fitter.fit_many(options)
        ranked=sorted(zip(options,fits),key=lambda x:(x[1]['calibration_nll'],x[0]))
        current=ranked[0][0]
        trace.append(dict(method='greedy',size=size,subset=list(current),
                          calibration_nll=ranked[0][1]['calibration_nll'],
                          runner_up_calibration_nll=ranked[1][1]['calibration_nll'] if len(ranked)>1 else None))
        if size in SIZES: chosen[('greedy',size)]=current
        save(); print(f'{case} greedy size {size}: {current}',flush=True)
    # 2: fixed ranking from the single complete fit; refit each selected top-k set.
    ranking=sorted(range(n),key=lambda i:(-full['weights'][i],i))
    for size in SIZES:
        subset=tuple(sorted(ranking[:size])); fitter.fit(subset)
        chosen[('full_topk',size)]=subset
    save()
    # 3: fit-prune-refit; reuse each selected state for the entire elimination path.
    current=all_indices
    while len(current)>min(SIZES):
        fit=fitter.fit(current)
        remove=min(zip(current,fit['weights']),key=lambda x:(x[1],x[0]))[0]
        trace.append(dict(method='iterative_prune',size=len(current),removed=remove,
                          removed_weight=fit['weights'][current.index(remove)]))
        current=tuple(i for i in current if i!=remove)
        fitter.fit(current)
        if len(current) in SIZES: chosen[('iterative_prune',len(current))]=current
        save(); print(f'{case} pruning: {len(current)} remain',flush=True)
    # All decisions are complete before reading validation for mixture evaluation.
    outputs=[]
    for (method,size),subset in sorted(chosen.items()):
        fit=fitter.fit(subset)
        outputs.append(dict(method=method,k=size,subset_indices=list(subset),
                            snapshot_ids=[candidates[i]['id'] for i in subset],weights=fit['weights'],
                            calibration_nll=fit['calibration_nll'],
                            validation_nll=evaluate(maps,subset,fit['weights'])))
    report=dict(case=case,config=config,fit_config=FIT,source_sha256=source_sha,
                candidate_count=n,full_fit=dict(subset_indices=list(all_indices),weights=full['weights'],
                calibration_nll=full['calibration_nll'],validation_nll=evaluate(maps,all_indices,full['weights'])),
                selections=outputs,selection_trace=trace,elapsed_seconds=time.monotonic()-started,
                distinct_fits=len(fitter.cache))
    atomic_json(folder/'results.json',report)
    print(json.dumps(report,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['plan','worker']); p.add_argument('--case',choices=list(cases()))
    p.add_argument('--max-fit-batch',type=int,default=48); a=p.parse_args()
    if a.stage=='plan':
        DEST.mkdir(parents=True,exist_ok=True)
        plan=dict(cases=cases(),subset_sizes=SIZES,paper=PAPER,fit=FIT,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        for c in plan['cases'].values(): assert Path(c['runs_csv']).is_file()
        atomic_json(DEST/'plan.json',plan); print(json.dumps(plan,indent=2)); return
    assert a.case; worker(a.case,a.max_fit_batch)

if __name__=='__main__': main()
