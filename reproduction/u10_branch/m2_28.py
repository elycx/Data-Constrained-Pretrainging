"""Post-hoc held-out comparison at equal snapshot count, no refitting."""
import os
import hashlib
import json
from pathlib import Path
import numpy as np

from audit import load,interval
import suffix_full as exp
from run import OUT,read,atomic_json

PAPER=OUT.parent/'paper_u10_c1e18'
PRED=Path('/cfs/homes/xcyle/project_artifacts/u10_refine')
DEST=exp.ROOT/'compare_m2'
assert os.environ['SLURM_JOB_ID']
result=dict(job=os.environ['SLURM_JOB_ID'])
T=9998336
def seq(p):
    assert np.isfinite(p).all() and p.min()>0
    return -np.log(p).reshape(4882,2048).mean(axis=1)

def equal28(probs,member):
    out=[]
    for p,m in zip(probs,member,strict=True):
        nll=float(seq(p).mean())
        out.append(dict(member=float(m),gain=float(m-nll),validation_nll=nll))
    return out

def compare():
    sel=read(exp.ROOT/'selection.json')
    w=np.load(exp.ROOT/'weights.npy')[sel['best']['L1_joint']]
    wt=dict(zip(sel['ids'],w,strict=True))
    sums=np.zeros((2,T))
    mix=np.zeros(T)
    means=np.zeros(2)
    mass=np.zeros(2)
    count=0
    for role,parts in [('stable',exp.STAGES),('branch',exp.TASKS)]:
        for j in range(len(parts)):
            folder,items=exp.predictions(role,j)
            with (folder/'val.f32.zst').open('rb') as f:
                for s in items:
                    i,c=s['anchor'],s['epoch']
                    ww=wt[f'A{i}-C{c}']
                    if ww<=1e-10: continue
                    x=load(f,s['val']).astype(np.float64)
                    prob=np.exp(x)
                    sums[c]+=ww*prob
                    means[c]+=ww*s['val']['nll']
                    mass[c]+=ww
                    if c==1:
                        assert 125<=i<=152
                        count+=1
                        mix+=prob/28
    assert count==28 and abs(mass.sum()-1)<1e-8
    full=seq(sums.sum(axis=0))
    target=read(exp.ROOT/'summary.json')['selected']['L1_joint']['validation_nll']
    assert abs(full.mean()-target)<1e-8
    y=seq(mix)
    groups=[float(seq(a/b).mean()) for a,b in zip(sums,mass,strict=True)]
    result['joint']=dict(mass_stable_decay=mass.tolist(),group_means=(means/mass).tolist(),
         member=float(means.sum()),validation_nll=target,gain=float(means.sum()-target),
         group_nll=groups,between_group_gain=float(np.dot(groups,mass)-target))
    eq=[r['val']['nll'] for j in range(len(exp.TASKS)) for r in exp.predictions('branch',j)[1]
        if r['epoch']==1 and 125<=r['anchor']<=152]
    result['shared28']=equal28([mix],[np.mean(eq)])[0]
    result['paper28']={}
    del sums,mix
    for name,ix in [('last',np.arange(29,57)),('spaced',np.rint(np.linspace(3,56,28)).astype(int))]:
        assert len(set(ix))==28
        m=np.zeros(4)
        q=np.zeros((4,T))
        for seed in (0,1):
            key=f'matched-m2-s{seed}'
            snaps=read(PAPER/key/'completed.json')['snapshots']
            for pos,idx in enumerate(ix):
                s=snaps[idx]
                assert s['epoch']==58+idx
                raw=(PRED/key/'snapshots'/('cycle_%03d'%s['cycle'])/'val_nll.f16').read_bytes()
                assert hashlib.sha256(raw).hexdigest()==s['validation']['sha256']
                nll=np.frombuffer(raw,np.float16).astype(np.float64)
                p=np.exp(-nll)/28
                for row in (seed,2+(pos+seed)%2):
                    q[row]+=p
                    m[row]+=nll.mean()/28
        sub=equal28(q,m)
        avg=(seq(q[2])+seq(q[3]))/2
        result['paper28'][name]=dict(epochs=(ix+58).tolist(),single=sub[:2],cross=sub[2:],
          cross_mean=float(avg.mean()),delta_vs_shared_equal=float((y-avg).mean()),
          delta_vs_shared_all=float((full-avg).mean()))
        del q
    diff=full-np.asarray(read(PAPER/'matched-m2/paper_rows.json'))
    result['shared_minus_m2']=dict(diff=float(diff.mean()),text_interval=interval(diff,32))
    print(json.dumps(result))
    atomic_json(DEST/'results.json',result)
compare()
