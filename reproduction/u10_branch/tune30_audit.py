"""Independently recompute selected calibration and validation mixtures on CPU."""
import os
import sys
import numpy as np
from audit import load,interval
from tune30 import DEST, ROOT, REF, OUT, SPEC, STORE, read, digest, verify, atomic_json
from tune30_control import PAPER

def audit(name):
    folder=DEST/name
    packed=STORE/name
    cfg=read(folder/'config.json')
    c=cfg['cell']
    assert c['key']==name and cfg['design']==digest(SPEC)
    data=read(folder/'complete.json')
    sel=read(folder/'selection.json')
    scores=read(folder/'result.json')
    assert data['identity']==cfg==sel['identity']==scores['identity']
    rows=data['snapshots']
    verify(c,rows,c['stable_to'])
    assert sel['ids']==[f"A{r['anchor']}-C{r['epoch']}" for r in rows]
    r=scores['selected']
    k=r['k']
    b=r['last']
    assert r['first']==b-k+1 and r['flops']<=1e18
    j=sel['choice']
    assert scores['results'][j]==r==min(scores['results'],key=lambda t:(t['calibration_nll'],t['k']))
    w=np.array(sel['weights'][j])
    mask=np.array([s['anchor']<=b and (s['epoch']==0 or s['anchor']>b-k) for s in rows])
    group=np.array([s['epoch'] for s in rows])
    assert w.min()>=0 and abs(w.sum()-1)<1e-9 and not w[~mask].any()
    assert sum(mask)==b+k and sum(group[mask])==k
    assert abs(w[group==0].sum()-r['stable_mass'])<1e-9
    out=dict(job=os.environ['SLURM_JOB_ID'],name=name,k=k,n_candidates=int(mask.sum()),
             n_active=[int(((w>1e-10)&(group==i)).sum()) for i in (0,1)])
    for split,metric,n in [('calib','calibration_nll',2097152),('val','validation_nll',9998336)]:
        pred=np.zeros((2,n))
        with (packed/f'{split}.f32.zst').open('rb') as f:
            for i in np.flatnonzero(w):
                v=load(f,rows[i][split])
                pred[group[i]]+=w[i]*np.exp(v.astype(np.float64))
        mix=pred.sum(axis=0)
        seq=-np.log(mix).reshape(-1,2048).mean(axis=1)
        out[metric]=float(seq.mean())
        assert abs(out[metric]-r[metric])<1e-9
        if split=='val':
            assert np.max(np.abs(seq-np.array(read(folder/'best_rows.json'))))<1e-9
            out['group_nll']=[float(-np.log(pred[i]/w[group==i].sum()).mean()) if w[group==i].sum() else None for i in (0,1)]
        else:
            with (packed/'calib.f32.zst').open('rb') as f:
                out['gap']=max(0.,max(float((np.exp(load(f,rows[i][split]).astype(np.float64))/mix).mean())-1.
                                      for i in np.flatnonzero(mask)))
            assert out['gap']<1.01e-7
        print(name,metric,out[metric],flush=True)
    for label,ref in [('m2_joint',read(PAPER/'rows.json')),('previous',read(REF/'sequences.json')['best']['L1_joint'])]:
        gain=np.array(ref)-seq
        out[label]=dict(gain=float(gain.mean()),paired_text_ci95={str(n):interval(gain,n) for n in (8,32)})
    print(out,flush=True)
    dest=folder/'audit_cpu.json'
    if dest.exists():
        assert {**read(dest),'job':out['job']}==out
    else:
        atomic_json(dest,out)

if __name__=='__main__':
    assert os.environ['SLURM_JOB_ID'] and len(sys.argv)>1
    for name in sys.argv[1:]:
        audit(name)
