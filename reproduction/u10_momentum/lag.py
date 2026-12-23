"""Validation true-token log probabilities. Compare equal epoch separations at matched decay endpoints."""
from diversity import ROOT, read, atomic_json, frame
import numpy as np
import os
out={}
for name in ['b95','b99','b90','b70','b80','b98']:
    d=ROOT/name
    s=[x for x in read(d/'complete.json')['snapshots'] if x['anchor']>=184 and x['role']=='decay']
    e=np.array([x['anchor'] for x in s])
    if not out: ep=e
    assert np.array_equal(ep,e)
    # Accumulate exact pairwise log-probability distances in float64 with matrix products.
    z=np.stack([frame(d,x) for x in s])
    z-=z.mean(axis=0)
    gram=(z@z.T)/z.shape[1]
    del z
    dist=gram.diagonal()[:,None]+gram.diagonal()[None,:]-2*gram
    gaps=e[None,:]-e[:,None]
    rec={}
    for lo,hi in [(1,1),(2,2),(3,5),(6,10),(11,15),(16,24),(25,36)]:
        v=dist[(gaps>=lo)&(gaps<=hi)]
        rec[f'{lo}-{hi}']=dict(n=len(v),msd=float(v.mean()))
    triples=[(i,i+1,i+2) for i in range(len(e)-2) if e[i+2]-e[i]==2]
    rec['mean_cosine_of_adjacent_changes']=float(np.mean([(dist[i,k]-dist[i,j]-dist[j,k])/(2*np.sqrt(dist[i,j]*dist[j,k])) for i,j,k in triples]))
    out[name]=rec
    print(name,len(s),len(triples),rec)
atomic_json(ROOT/'lag_decay.json',dict(job=os.getenv('SLURM_JOB_ID'),epochs=ep.tolist(),values=out))
