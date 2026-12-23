"""Use one q=1 full trajectory per trial. Shared prefixes require identical earlier schedules."""
from pathlib import Path
import os, sys, math, gc, fcntl
from unittest.mock import patch
from fractions import Fraction
import numpy as np
import train as t
from train import q,read,atomic_json,digest,PRE,ROOT

SEARCH=ROOT/'search'
# entries: depth, LR x100, WD x100, A x100, y x100, terminal momentum x100
def ramp(c,i,m):
    j=i-c['warm']-1
    x=Fraction(j,c['epochs']-c['warm']-1)
    y=Fraction(round(c['y']*100),100)
    f=max(0,(x-y)/(1-y))
    return .95-(.95-m)*float(f)

def config(params):
    depth,lr,wd,A,y,b=params
    assert depth in (8,9,10) and 50<=b<100 and b!=95 and 20<=y<=60
    c=dict(q.config('u10',depth,lr,wd,A,y),reuse=0)
    q.verify(c)
    m=b/100
    c.update(beta_min=m,end=c['epochs'],params=list(params),code=digest(__file__),trainer=digest(t.__file__))
    c['momentum']=[ramp(c,i,m) for i in range(1,c['end']+1)]
    assert all(v==.95 for v in c['momentum'][:c['first']-1])
    assert abs(c['momentum'][-1]-m)<1e-12 and c['momentum'][c["first"]-1]!=.95
    pre=t.plan('prefix97')
    keys='seed U C data depth N E batch warm leading peak_lr peak_wd lr wd base_lr_multiplier base_wd transfer_epochs'.split()
    reuse=all(c[k]==pre[k] for k in keys) and c['stages'][:97]==pre['stages'][:97] and c['momentum'][:97]==pre['momentum']
    c['shared']=97 if reuse else 0
    return c

def run(name):
    import torch
    from cycle_grid import runtime as rt
    d=SEARCH/name
    c=read(d/'config.json')
    assert config(c['params'])==c
    for s,h in c['data'].items():assert digest(q.data(c['U'])/f'{s}.bin')==h['sha256']
    with (d/'lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('TRIAL',name,c['params'],c['shared'],c['epochs'],c['first'],c['flops'])
        if not (d/'complete.json').exists():
            # In the original trainer PRE is the fresh-start destination.
            # A non-shared trial always builds its own optimizer and starts at row zero.
            with patch.object(t,'PRE',PRE if c['shared'] else d),patch.object(t,'beta',lambda i,m:ramp(c,i,m)):
                t.train(c,d)
        record=read(d/'complete.json')
        seq=record['snapshots']
        assert record['config']==c and [r['anchor'] for r in seq]==list(range(1,c['epochs']+1))
        assert [r['role'] for r in seq]==c['stages'] and [r['momentum'] for r in seq]==c['momentum']
        if c['shared']:assert seq[:97]==read(PRE/'complete.json')['snapshots']
        assert seq[-1]['updates']==math.ceil(c['leading']/240)+c['epochs']*21
        assert all(r['val']['tokens']==9998336 and r['calib']['tokens']==2097152 for r in seq)
        gc.collect()
        torch.cuda.empty_cache()
        original=rt.read_snapshot
        def fetch(path,s,row):
            return original(PRE if row['anchor']<=c['shared'] else path,s,row)
        if not (d/'result.json').exists():
            with patch.object(rt,'read_snapshot',fetch),patch.object(q.engine,'role',q.role):
                q.engine.score(c,d,d,seq)
        r=read(d/'result.json')
        assert r['gap']<=1e-7 and len(r['weights'])==c['epochs'] and r['config']==c
        assert abs(np.mean(read(d/'rows.json'))-r['validation_nll'])<1e-9
        print('VERIFIED',name,r['validation_nll'],r['active'])
if __name__=='__main__':run(sys.argv[1])
