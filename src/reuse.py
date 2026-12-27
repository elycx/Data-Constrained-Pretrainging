"""M=1 offline geometry, reference centers, shared FLOPs and CSV helpers from ls10_grid/design.py."""
from pathlib import Path
import csv, math
from fractions import Fraction
from itertools import product
from collections import defaultdict
import numpy as np

OUT=Path(__file__).resolve().parent
SIZES=[(20,12),(30,12),(20,11),(20,13),(30,13),(30,14)]
LENGTHS=(61,81,101,121)
BASE={20:(.31910171122855335,1.4433418793265989),
      30:(.18120266220667428,1.0191848315494516)}
EXPS=(.4057397539143292,.3942874712002107)
RATE=1.25
def table(name,rows):
    with (OUT/name).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

from training_recipe import geometry, decay_positions


def positions(li,a100):
    return list(decay_positions(li,a100))


def opt(u,d):
    n=geometry(u,d)[0]
    elr,wd=[t*(n/64806912)**p for t,p in zip(BASE[u],EXPS)]
    return elr/wd,wd

def groups(rows,key):
    g=defaultdict(list)
    for r in rows:g[r[key]].append(r)
    return g

def paths(rows):
    result=[]
    for name,sub in groups(rows,'trajectory').items():
        a=max(sub,key=lambda r:r['LI'])
        js=[int(q) for q in a['decay_epochs'].split()]
        for r in sub:
            assert [j for j in js if j<=r['LI']]==[int(q) for q in r['decay_epochs'].split()]
            for f in ['N','U_M','LR_multiplier','peak_WD','seed','LS','slope',
                      'warmup_end_wd_factor','stable_wd_factor']:assert a[f]==r[f]
        result.append({**a,'readouts_LI':' '.join(str(z['LI']) for z in sub)})
    return result

def shared_cost(longest):
    # Exact optimizer/data/role prefixes. No merging after two paths diverge.
    unique=set()
    cost=0
    for a in longest:
        n,row,e,s,w=geometry(a['U_M'],a['depth'])
        prefix=a['prefix_group']
        if prefix not in unique:
            unique.add(prefix);cost+=row*(w+10*e)
        js={int(x) for x in a['decay_epochs'].split()}
        for j in range(1,a['LI']+1):
            prefix+=('D' if j in js else 'S')
            if prefix not in unique:
                unique.add(prefix);cost+=row*e
    return round(cost)

def stats(rows):
    p=paths(rows)
    independent=sum(r['C'] for r in rows)
    cuts=sum(r['C'] for r in p)
    reuse=shared_cost(p)
    assert 0<reuse<=cuts<=independent
    return dict(points=len(rows),paths=len(p),groups=len(groups(rows,'prefix_group')),
        naive_hours=independent/1e18*RATE,cut_hours=cuts/1e18*RATE,
        shared_hours=reuse/1e18*RATE,train_flops_shared=reuse)

def check_rank(rows):
    xs=np.log([[r['A'],r['LR_multiplier'],r['peak_WD']] for r in rows])
    x,y,z=((xs-xs.mean(axis=0))/xs.std(axis=0)).T
    X=np.column_stack([np.ones(len(x)),x,y,z,x*x,y*y,z*z,x*y,x*z,y*z])
    assert np.linalg.matrix_rank(X)==10
    return round(float(np.linalg.cond(X)),3)
