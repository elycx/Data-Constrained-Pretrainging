"""Inference-constrained jointly weighted greedy and budget-adapted paper selection."""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import time
import uuid
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from cim_common import BASE,ROOT,GRID,MODELS,RUNS,atomic_json

def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    temp.write_text(json.dumps(obj,indent=2)+'\n');os.replace(temp,path)

SOLVER=dict(name='SLSQP-simplex-newton-polish-v2',ftol=1e-10,maxiter=2000,gap_tol=1e-7)
JOB_START=time.monotonic()

class Fits:
    def __init__(self,logp,ids,folder):
        self.logp=np.asarray(logp,dtype=np.float64);self.ids=ids;self.folder=folder
        self.shift=self.logp.max(axis=0);self.p=np.exp(self.logp-self.shift)
        assert np.isfinite(self.p).all() and np.all(self.p>0)
        self.singles=-self.logp.mean(axis=1);self.calls=0;self.iterations=[]
        self.backend=os.environ.get('CIM_WEIGHT_DEVICE','cuda' if os.environ.get('SLURM_JOB_GPUS') else 'cpu')
        if self.backend=='cuda':
            import torch
            assert torch.cuda.is_available(), 'GPU weight fitting requires a Slurm GPU allocation'
            self.torch=torch;self.pg=torch.from_numpy(self.p).cuda();self.sg=torch.from_numpy(self.shift).cuda()
    def loss(self,subset,w):
        if self.backend=='cuda':
            t=self.torch;ww=t.as_tensor(np.asarray(w),device='cuda',dtype=t.float64)
            return float(-(self.sg+t.log(ww@self.pg[subset])).mean().item())
        return float(-np.mean(self.shift+np.log(np.asarray(w)@self.p[subset])))
    def fit(self,subset):
        self.folder.mkdir(parents=True,exist_ok=True)
        names=[self.ids[i] for i in sorted(subset)]
        key=hashlib.sha256(json.dumps([SOLVER,names],sort_keys=True).encode()).hexdigest()
        with (self.folder/f'{key}.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            return self._fit(subset)
    def _fit(self,subset):
        if time.monotonic()-JOB_START>13500:
            print('SAFE_STOP selection; all completed fits committed',flush=True)
            raise SystemExit(75)
        subset=sorted(subset);names=[self.ids[i] for i in subset]
        key=hashlib.sha256(json.dumps([SOLVER,names],sort_keys=True).encode()).hexdigest()
        path=self.folder/f'{key}.json'
        if path.exists():
            result=json.loads(path.read_text());assert result['ids']==names
            assert abs(self.loss(subset,result['weights'])-result['loss'])<1e-9
            return dict(result,subset=subset)
        start=time.monotonic();p=self.p[subset];k=len(subset)
        pg=self.pg[subset] if self.backend=='cuda' else None
        def fun(w):
            if self.backend=='cuda':
                t=self.torch;ww=t.as_tensor(w,device='cuda',dtype=t.float64);q=ww@pg
                if bool((q<=0).any().item()):return 1e100,np.full(k,1e100)
                value=-(self.sg+t.log(q)).mean();gradient=-(pg/q).mean(dim=1)
                return float(value.item()),gradient.cpu().numpy()
            q=w@p
            if np.any(q<=0):return 1e100,np.full(k,1e100)
            return -np.mean(self.shift+np.log(q)),-np.mean(p/q,axis=1)
        if k==1:w=np.ones(1);nit=0;success=True
        else:
            # Keep scipy options separate from the persisted convergence specification.
            opt=minimize(fun,np.full(k,1/k),jac=True,method='SLSQP',bounds=[(0.,1.)]*k,
                         constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(k))],
                         options=dict(ftol=1e-10,maxiter=2000))
            w=np.maximum(opt.x,0);w/=w.sum();nit=opt.nit;success=opt.success
            gap=float(-fun(w)[1].min()-1)
            if not success or gap>1e-7:
                opt=minimize(fun,w,jac=True,method='SLSQP',bounds=[(0.,1.)]*k,
                             constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(k))],
                             options=dict(ftol=1e-13,maxiter=10000))
                w=np.maximum(opt.x,0);w/=w.sum();nit+=opt.nit;success=opt.success
            # Objective-change stopping can precede the requested KKT accuracy on
            # flat, highly correlated snapshots. Polish on the active simplex.
            for _ in range(20):
                value,g=fun(w)
                if -g.min()-1<=1e-7:break
                active=np.flatnonzero((w>1e-12)|(g<g@w-1e-9))
                if self.backend=='cuda':
                    t=self.torch;ww=t.as_tensor(w,device='cuda',dtype=t.float64)
                    ratios=pg[active.tolist()]/(ww@pg);h=(ratios@ratios.T/pg.shape[1]).cpu().numpy()
                else:
                    ratios=p[active]/(w@p)
                    h=ratios@ratios.T/p.shape[1]
                size=len(active)
                system=np.block([[h,np.ones((size,1))],[np.ones((1,size)),np.zeros((1,1))]])
                rhs=np.r_[-g[active],0.]
                direction=np.zeros(k);direction[active]=np.linalg.lstsq(system,rhs,rcond=1e-13)[0][:-1]
                negative=direction<0
                alpha=min(1.,float(np.min(-w[negative]/direction[negative]))) if np.any(negative) else 1.
                for __ in range(30):
                    trial=np.maximum(w+alpha*direction,0);trial/=trial.sum()
                    if fun(trial)[0]<=value+1e-14:break
                    alpha*=.5
                w=trial;nit+=1
        loss,grad=fun(w);gap=max(0.,float(-grad.min()-1))
        if not success or gap>1e-7:raise RuntimeError(f'Unconverged simplex fit {names}: gap={gap}, iterations={nit}')
        result=dict(ids=names,weights=w.tolist(),loss=float(loss),gap=gap,iterations=nit,seconds=time.monotonic()-start,solver=SOLVER,backend=self.backend)
        atomic_json(path,result);self.calls+=1;self.iterations.append(nit)
        return dict(result,subset=subset)

def greedy(fits,kmax):
    n=len(fits.ids);chosen=[int(np.argmin(fits.singles))]
    path=[dict(fits.fit(chosen),strategy='greedy-1')];trace=[]
    for size in range(2,kmax+1):
        trials=[fits.fit(chosen+[j]) for j in range(n) if j not in chosen]
        trials.sort(key=lambda r:(r['loss'],r['ids']))
        best=trials[0]
        if best['loss']>path[-1]['loss']+1e-7:raise RuntimeError('Joint fit increased loss relative to feasible old subset')
        chosen=best['subset'];path.append(dict(best,strategy=f'greedy-{size}'))
        trace.append(dict(size=size,best=best['loss'],runner_up=trials[1]['loss'] if len(trials)>1 else None))
    return path,trace

def em30(fits,subset):
    if fits.backend=='cuda':
        t=fits.torch;p=fits.pg[subset];w=t.ones(len(subset),device='cuda',dtype=t.float64)/len(subset)
        for it in range(30):
            new=(w[:,None]*p/(w@p)).mean(dim=1);new/=new.sum()
            difference=float((new-w).abs().max().item());w=new
            if difference<1e-6:break
        values=w.cpu().numpy()
        return dict(subset=list(subset),ids=[fits.ids[i] for i in subset],weights=values.tolist(),loss=fits.loss(subset,values),iterations=it+1)
    p=fits.p[subset];w=np.ones(len(subset))/len(subset)
    for it in range(30):
        new=np.mean(w[:,None]*p/(w@p),axis=1);new/=new.sum()
        if np.max(abs(new-w))<1e-6:w=new;break
        w=new
    return dict(subset=list(subset),ids=[fits.ids[i] for i in subset],weights=w.tolist(),loss=fits.loss(subset,w),iterations=it+1)

def paper(fits,age,kmax,converged):
    n=len(age);scored=[];age=np.asarray(age)
    weights={'equal':np.ones(n),'linear-age':age.max()+1-age}
    weights.update({f'decay{t}':np.exp(-age/t) for t in [.5,1,2,4,8]})
    weights.update({f'softmax{t}':np.exp(-(fits.singles-fits.singles.min())/t) for t in [.005,.01,.02,.05,.1]})
    for k in range(1,int(age.max())+2):
        subset=np.flatnonzero(age<k).tolist()
        if len(subset)>kmax:continue
        for name,w in weights.items():
            ww=w[subset];ww=ww/ww.sum()
            scored.append(dict(subset=subset,weights=ww.tolist(),loss=fits.loss(subset,ww),strategy=f'last{k}-{name}'))
    order=np.argsort(fits.singles,kind='stable')
    for k in range(1,kmax+1):
        subset=sorted(order[:k].tolist());w=np.ones(k)/k
        scored.append(dict(subset=subset,weights=w.tolist(),loss=fits.loss(subset,w),strategy=f'top{k}-equal'))
    shortlist={len(s['subset']) for s in sorted(scored,key=lambda s:s['loss'])[:4]}
    for k in range(1,int(age.max())+2):
        subset=np.flatnonzero(age<k).tolist()
        if len(subset) not in shortlist or not 2<=len(subset)<=kmax:continue
        r=fits.fit(subset) if converged else em30(fits,subset)
        scored.append(dict(r,strategy=f'last{k}-fitted'))
    best=min(scored,key=lambda s:s['loss'])
    return dict(best,ids=[fits.ids[i] for i in best['subset']])

def catalog(group):
    d=int(group['depth']);b=int(group['budget_per_trajectory']);m=int(group['M']);candidates=[]
    for seed in range(m):
        run_id=f'd{d}_B{b}_s{seed}';folder=BASE/'runs'/run_id
        complete=json.loads((folder/'complete.json').read_text())
        row=complete['identity']['run']
        assert int(row['N'])==int(group['N']) and int(row['budget_per_trajectory'])==b and int(row['seed'])==seed
        assert complete['training_target_tokens']>=20_000_000 and complete['rows']==int(group['sequence_rows_per_trajectory'])
        assert complete['updates']==int(group['updates_per_trajectory'])
        for snap in complete['snapshots']:
            for split in ['calib','val']:
                path=Path(snap[split]['path'])
                assert path.stat().st_size==snap[split]['tokens']*4
            candidates.append(dict(**snap,run_id=run_id,seed=seed,id=f'{run_id}:s{snap["index"]:03d}'))
    assert len(candidates)==int(group['native_candidates'])
    return candidates

def matched(candidates,group):
    n=int(group['primary_candidates']);m=int(group['M']);base,extra=divmod(n,m)
    # Predeclared deterministic seed rotation, independent of all held-out losses.
    rotation=(int(group['C'])//(5*10**16)+int(group['depth']))%m
    extras={(rotation+i)%m for i in range(extra)};out=[]
    for seed in range(m):
        rows=[r for r in candidates if r['seed']==seed];q=base+(seed in extras)
        idx=[len(rows)-1] if q==1 else np.rint(np.linspace(0,len(rows)-1,q)).astype(int).tolist()
        assert len(set(idx))==q
        out.extend(rows[i] for i in idx)
    assert len(out)==n and len({r['seed'] for r in out})==m
    return out

def mixture_audit(candidates,subset,w,split='val'):
    arrays=[np.memmap(candidates[j][split]['path'],dtype=np.float32,mode='r') for j in subset]
    total=0.;n=len(arrays[0]);block_sums=[];block_counts=[];late_total=0.;late_count=0
    for start in range(0,n,262144):
        mix=np.full(min(262144,n-start),-np.inf)
        for a,ww in zip(arrays,w):
            if ww>0:mix=np.logaddexp(mix,np.log(ww)+a[start:start+262144].astype(np.float64))
        assert np.isfinite(mix).all()
        losses=-mix;total+=losses.sum()
        for at in range(0,len(losses),32768):
            block=losses[at:at+32768];block_sums.append(float(block.sum()));block_counts.append(len(block))
        late=losses.reshape(-1,2048)[:,-256:];late_total+=late.sum();late_count+=late.size
    return dict(nll=float(total/n),block_sums=block_sums,block_counts=block_counts,late_prefix_nll=float(late_total/late_count))

def score(index, inference_budgets=None, selection_name="selection"):
    inference_budgets = inference_budgets or [600_000_000,1_200_000_000,2_400_000_000]
    group=GRID[index]
    if group['feasible']!='True':return
    model=next(r for r in MODELS if r['N_paper']==group['N'])
    folder=BASE/selection_name/f'C{group["C"]}_M{group["M"]}_d{group["depth"]}'
    if (folder/'complete.json').exists():print('Preserve scored group',index,flush=True);return
    native=catalog(group);results=[];matched_ids=None
    for pool in ['matched','native']:
        candidates=matched(native,group) if pool=='matched' else native
        ids=[r['id'] for r in candidates]
        if pool=='native' and ids==matched_ids:
            # Identical ordered inputs, budgets and deterministic solver: reuse
            # the complete audited result, rather than repeat the same scan.
            results.extend(dict(r,pool='native') for r in list(results) if r['pool']=='matched')
            atomic_json(folder/'native_greedy_path.json',json.loads((folder/'matched_greedy_path.json').read_text()))
            print('SCORED',index,pool,'identical pool; reused matched audited results',flush=True)
            continue
        if pool=='matched':matched_ids=ids
        logp=np.stack([np.memmap(r['calib']['path'],dtype=np.float32,mode='r') for r in candidates])
        fits=Fits(logp,ids,BASE/'fits');del logp
        age=[len([r for r in candidates if r['seed']==s['seed'] and r['row']>s['row']]) for s in candidates]
        caps=[min(len(ids),int(i//int(model['decode_budget_flops_per_token']))) for i in inference_budgets]
        path,trace=greedy(fits,max(caps))
        atomic_json(folder/f'{pool}_greedy_path.json',dict(path=path,trace=trace,candidates=candidates))
        for inference,kmax in zip(inference_budgets,caps):
            eligible=path[:kmax];lowest=min(r['loss'] for r in eligible)
            chosen=next(r for r in eligible if r['loss']<=lowest+1e-6)
            methods={'weighted_greedy':chosen,'paper30':paper(fits,age,kmax,False),'paper_converged':paper(fits,age,kmax,True)}
            for method,r in methods.items():
                subset=r['subset'];w=r['weights']
                # Exact zero weights do not require executing a model.
                keep=[i for i,ww in enumerate(w) if ww>0];subset=[subset[i] for i in keep];w=[w[i] for i in keep]
                assert len(subset)*int(model['decode_budget_flops_per_token'])<=inference
                key=hashlib.sha256(json.dumps([[candidates[j]['id'] for j in subset],w]).encode()).hexdigest()
                audit_path=BASE/'mixture_audits'/f'{key}.json'
                if audit_path.exists():audit=json.loads(audit_path.read_text())
                else:
                    audit={split:mixture_audit(candidates,subset,w,split) for split in ['calib','val']}
                    assert abs(audit['calib']['nll']-fits.loss(subset,w))<1e-9
                    atomic_json(audit_path,audit)
                value=audit['val']['nll']
                members=[dict(id=candidates[j]['id'],seed=candidates[j]['seed'],run_id=candidates[j]['run_id'],epoch=candidates[j]['epoch'],weight=ww) for j,ww in zip(subset,w)]
                results.append(dict(C=int(group['C']),I=inference,M=int(group['M']),N=int(group['N']),R=float(group['R_actual']),pool=pool,method=method,
                                    n_pool=len(ids),kmax=kmax,k=len(subset),calibration_nll=fits.loss(subset,w),validation_nll=value,
                                    actual_inference_flops=len(subset)*int(model['decode_budget_flops_per_token']),strategy=r['strategy'],members=members,
                                    audit_path=str(audit_path),late_prefix_validation_nll=audit['val']['late_prefix_nll'],
                                    actual_training_flops=int(group['actual_train_flops']),model_total_parameters=int(model['N_total']),
                                    per_model_inference_flops=int(model['decode_budget_flops_per_token']),
                                    canonical_updates_per_trajectory=int(group['updates_per_trajectory']),
                                    candidate_pool_limits_k=len(ids)<=inference//int(model['decode_budget_flops_per_token']),
                                    unused_inference_fraction=1-len(subset)*int(model['decode_budget_flops_per_token'])/inference))
        print('SCORED',index,pool,'new_fits',fits.calls,flush=True)
    atomic_json(folder/'complete.json',dict(group=group,results=results))

def benchmark():
    source=ROOT/'reproduction/outputs/u20_n100_b64/k64/single/runs/U20M_d11_R64_elr0.3967_wd1.132_s0'
    raw=np.memmap(source/'calib_nll.f16',dtype=np.float16,mode='r',shape=(32,2097152))
    idx=np.rint(np.linspace(0,31,8)).astype(int)
    fits=Fits(-raw[idx].astype(np.float64),[f'legacy-bench-{i}' for i in idx],BASE/'benchmark_fits')
    start=time.monotonic();path,trace=greedy(fits,4)
    result=dict(seconds=time.monotonic()-start,new_fits=fits.calls,iterations=fits.iterations,rows=2097152,candidates=8,k=4,
                max_gap=max(r['gap'] for r in path),path=path,trace=trace)
    atomic_json(BASE/'selection_benchmark.json',result);print(json.dumps({k:v for k,v in result.items() if k not in ['path','trace']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int);p.add_argument('--benchmark',action='store_true');p.add_argument("--inference-budget",type=int);p.add_argument("--selection-name",default="selection");a=p.parse_args()
    if a.benchmark:benchmark()
    else:score(a.index,[a.inference_budget] if a.inference_budget else None,a.selection_name)
