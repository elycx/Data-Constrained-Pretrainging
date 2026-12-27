"""Prefix sharing and costs for the current LS10 search."""
from collections import defaultdict
from training_recipe import geometry, decay_positions

RATE=1.25

def positions(li,a100):
    return list(decay_positions(li,a100))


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
