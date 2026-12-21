"""Fit both M=2 trajectories in one simplex using only the saved per-token NLLs."""
import hashlib
import os
from pathlib import Path
import numpy as np
from cim_fine.cim_select import Fits
from tune30 import OUT, DEST, atomic_json, digest, read

DATA=Path('/cfs/homes/xcyle/project_artifacts/u10_refine')
SOURCE=OUT.parent/'paper_u10_c1e18'
TARGET=DEST/'m2_joint'

def values(name,s,split):
    meta=s[{'calib':'calibration','val':'validation'}[split]]
    path=DATA/name/'snapshots'/("cycle_%03d"%s['cycle'])/(split+'_nll.f16')
    buf=path.read_bytes()
    assert hashlib.sha256(buf).hexdigest()==meta['sha256']
    x=np.frombuffer(buf,np.float16).astype(np.float64)
    assert len(x)==meta['tokens'] and np.isfinite(x).all()
    return -x

def refit():
    assert os.environ['SLURM_JOB_ID'] and os.environ['CIM_WEIGHT_DEVICE']=='cpu'
    pairs=[]
    for seed in (0,1):
        name=f'matched-m2-s{seed}'
        data=read(SOURCE/name/'completed.json')
        assert data['identity']['sha']==digest(SOURCE/'paper.json')
        assert [s['epoch'] for s in data['snapshots']]==list(range(58,115))
        pairs.extend((name,s) for s in data['snapshots'])
    ids=[f"{name}@{s['cycle']}" for name,s in pairs]
    mat=np.stack([values(name,s,'calib') for name,s in pairs])
    assert mat.shape==(114,2097152)
    print('CANDIDATES',mat.shape,flush=True)
    sol=Fits(mat,ids,TARGET/'fits').fit(list(range(len(ids))))
    assert sol['ids']==ids and sol['gap']<=1e-7
    w=np.asarray(sol['weights'])
    assert min(w)>=0 and abs(w.sum()-1)<1e-9
    atomic_json(TARGET/'selection.json',dict(ids=ids,weights=w.tolist(),calibration_nll=sol['loss'],gap=sol['gap']))
    pred=np.zeros(9998336)
    for wi,(name,s) in zip(w,pairs,strict=True):
        pred+=wi*np.exp(values(name,s,'val'))
    seq=-np.log(pred).reshape(-1,2048).mean(axis=1)
    score=dict(job=os.environ['SLURM_JOB_ID'],method='all_114_joint_simplex',calibration_nll=sol['loss'],
               gap=sol['gap'],validation_nll=float(seq.mean()),seed_mass=w.reshape(2,57).sum(axis=1).tolist(),
               active_by_seed=(w.reshape(2,57)>1e-10).sum(axis=1).tolist(),weights=w.tolist(),ids=ids)
    print({k:v for k,v in score.items() if k not in ('ids','weights')},flush=True)
    frozen=read(SOURCE/'matched-m2/score.json')['simplex']
    assert abs(frozen['calibration_nll']-sol['loss'])<1e-8 and abs(frozen['validation_nll']-seq.mean())<1e-7
    atomic_json(TARGET/'rows.json',seq.tolist())
    atomic_json(TARGET/'score.json',score)

if __name__=='__main__':
    refit()
