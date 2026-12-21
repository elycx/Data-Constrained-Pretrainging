"""Paired stable-anchor and decay endpoint ablation in the archived U20 experiment."""
import json, os, hashlib, subprocess
from pathlib import Path
import numpy as np
from cim_fine.cim_select import Fits

here=Path(__file__).resolve().parent
label=['m0-00-e60','m0-08-e60'][int(os.environ['SLURM_ARRAY_TASK_ID'])]
folder=here.parents[1]/'u20_d13_fixed_prefix_cycle30_search/trials'/label
read=lambda path:json.loads(path.read_text())
snaps=read(folder/'cycle/complete.json')['snapshots']
assert [s['role'] for s in snaps]==['trunk','end']*30
assert [s['trained_epochs'] for s in snaps]==list(range(1,61))
def load(split):
    with (folder/'cycle'/f'{split}.f32.zst').open('rb') as f:
        for s in snaps:
            v=s[split]
            f.seek(v['offset'])
            data=subprocess.run(['zstd','-dq','-c'],input=f.read(v['bytes']),stdout=subprocess.PIPE,check=True).stdout
            x=np.frombuffer(data,np.uint8).reshape(4,-1).T.copy().view(np.float32).ravel()
            assert x.size==v['tokens'] and hashlib.sha256(x).hexdigest()==v['sha256']
            assert abs(x.mean(dtype=np.float64)+v['nll'])<1e-9
            yield x
def reference(name,parity):
    record=read(folder/'scores'/name/'result.json')
    assert record['positions']==list(range(1+parity,61,2))
    w=np.zeros(60)
    w[parity::2]=record['weights']
    return w,record['calibration_nll'],record['validation_nll']
refs=[reference('stable_trunk_only',0),reference('equal_cost_60e_30snap',1)]
fit=Fits(np.stack(list(load('calib'))),[f"{s['role']}-{s['trained_epochs']}" for s in snaps],here/label/'fits')
assert fit.backend=='cpu'
joint=fit.fit(list(range(60)))
assert joint['gap']<=1e-7
print('Joint fit',joint['loss'],sum(joint['weights'][0::2]),flush=True)
# Rank by weights from the joint calibration fit; refit the largest 30 and allow pure decay as a fallback.
ids=sorted(np.argsort(-np.array(joint['weights']),kind='stable')[:30].tolist())
small=fit.fit(ids)
assert small['gap']<=1e-7
w=np.zeros(60)
w[ids]=small['weights']
candidates=refs+[(np.array(joint['weights']),joint['loss'],None),(w,small['loss'],None)]
for w,c,v in candidates:
    assert abs(w.sum()-1)<1e-8 and w.min()>=0 and abs(fit.loss(list(range(60)),w)-c)<1e-8
del fit
mix=np.zeros((len(candidates),snaps[0]['val']['tokens']))
for i,x in enumerate(load('val')):
    prob=np.exp(x.astype(np.float64))
    for j,(w,c,v) in enumerate(candidates):
        if w[i]>0:mix[j]+=w[i]*prob
result=dict(job=os.environ['SLURM_JOB_ID'],trial=label)
for name,arr,(w,c,v) in zip(['stable','decay','joint','top30'],mix,candidates,strict=True):
    nll=-np.log(arr)
    if v is not None:assert abs(nll.mean()-v)<1e-8
    result[name]=dict(calib=c,val=float(nll.mean()),trunk_weight=float(sum(w[::2])),active=int((w>1e-10).sum()),weights=w.tolist())
    print(name,c,nll.mean(),sum(w[::2]),flush=True)
result['selected30']=min(['decay','top30'],key=lambda k:result[k]['calib'])
with (here/label/'result.json').open('x') as f:json.dump(result,f,indent=2)
