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
