"""Post-hoc FLOPs check at the selected K, moving the suffix earlier as a unit."""
import csv
import os
import sys
import numpy as np
from audit import load,interval
from tune30 import OUT, DEST, STORE, SPEC, read, digest, basepath, atomic_json
from tune30_control import PAPER
from cim_fine.cim_select import Fits

def compare(name):
    assert os.environ['SLURM_JOB_ID'] and os.environ['CIM_WEIGHT_DEVICE']=='cpu'
    folder=DEST/name
    ref=next(r for r in csv.DictReader((OUT.parent/'paper_u10_c1e18/summary.csv').open()) if r['mode']=='matched' and r['M']=='2')
    limit=int(ref['attention_C'])
    data=read(folder/'complete.json')
    scores=read(folder/'result.json')
    assert data['identity']==scores['identity'] and data['identity']['design']==digest(SPEC)
    c=data['identity']['cell']
    p=read(basepath(c['depth']))
    assert digest(basepath(c['depth']))==c['base']
    step=p['arch']['row_flops']*p['rows_per_epoch']
    best=scores['selected']
    k=best['k']
    delta=(best['flops']-limit+step-1)//step
    flops=best['flops']-delta*step
    assert flops<=limit<flops+step
    end=best['last']-delta
    start=end-k+1
    rows=[s for s in data['snapshots'] if s['anchor']<=end and (s['epoch']==0 or s['anchor']>=start)]
    assert [s['anchor'] for s in rows if s['epoch']]==list(range(start,end+1))
    assert [s['anchor'] for s in rows if not s['epoch']]==list(range(1,end+1))
    assert flops==(end+k)*step+p['leading']*p['arch']['row_flops']
    ids=[f"A{s['anchor']}-C{s['epoch']}" for s in rows]
    with (STORE/name/'calib.f32.zst').open('rb') as f:
        x=np.stack([load(f,s['calib']) for s in rows])
    print('REFIT',name,k,start,end,flops,limit,flush=True)
    result=Fits(x,ids,folder/'matched_fits').fit(list(range(len(ids))))
    assert result['gap']<=1e-7 and result['ids']==ids
    w=np.array(result['weights'])
    assert w.min()>=0 and abs(w.sum()-1)<1e-9
    mix=np.zeros(9998336)
    with (STORE/name/'val.f32.zst').open('rb') as f:
        for i in np.flatnonzero(w):
            mix+=w[i]*np.exp(load(f,rows[i]['val']).astype(np.float64))
    seq=-np.log(mix).reshape(-1,2048).mean(axis=1)
    gain=np.array(read(PAPER/'rows.json'))-seq
    out=dict(job=os.environ['SLURM_JOB_ID'],name=name,flops=flops,maximum=limit,shift=delta,k=k,
             first=start,last=end,active=int(sum(w>1e-10)),calibration_nll=result['loss'],gap=result['gap'],
             validation_nll=float(seq.mean()),reference='all_114_joint_simplex',
             m2_joint_gain=read(PAPER/'score.json')['validation_nll']-float(seq.mean()),
             paired_text_gain_ci95={str(n):interval(gain,n) for n in (8,32)})
    print(out,flush=True)
    path=folder/'strict_matched.json'
    if path.exists():
        assert {**read(path),'job':out['job']}==out
    else:
        atomic_json(path,out)

if __name__=='__main__':
    compare(sys.argv[1])
