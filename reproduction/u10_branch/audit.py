"""Verify both fixed K=58 mixtures and quantify the change on paired validation text."""
import hashlib
import math
import os
import subprocess
from pathlib import Path
import numpy as np
from run import OUT, IDS, PLAN, atomic_json, read, digest, decay

OLD = Path('/cfs/homes/xcyle/project_artifacts/u10_refine/lr090_wd080/cycle')


def load(f, meta):
    f.seek(meta['offset'])
    raw = subprocess.run(['zstd','-dq','-c'], input=f.read(meta['bytes']),
                         stdout=subprocess.PIPE, check=True).stdout
    values = np.frombuffer(raw,np.uint8).reshape(4,-1).T.copy().view(np.float32).ravel()
    assert len(values)==meta['tokens'] and hashlib.sha256(values).hexdigest()==meta['sha256']
    assert abs(values.mean(dtype=np.float64)+meta['nll'])<1e-9
    return values


def audit(folder, snaps, fit):
    w=np.array(fit['weights'])
    assert len(w)==len(IDS)==len(snaps) and w.min()>=0 and abs(w.sum()-1)<1e-9
    assert [s['anchor'] for s in snaps]==list(IDS)
    result={}
    for split,count,metric in [('calib',2097152,'calibration_nll'),('val',9998336,'validation_nll')]:
        mix=np.zeros(count)
        with (folder/f'{split}.f32.zst').open('rb') as f:
            for s,weight in zip(snaps,w,strict=True):
                vals=load(f,s[split])
                assert len(vals)==count
                mix+=weight*np.exp(vals.astype(np.float64))
        rows=-np.log(mix).reshape(-1,2048).mean(axis=1)
        result[metric]=float(rows.mean())
        assert abs(result[metric]-float(fit[metric]))<1e-8
    mean=float(w @ np.array([s['val']['nll'] for s in snaps]))
    result.update(weighted_member_nll=mean,ensemble_gain=mean-result['validation_nll'],
                  active=int((w>1e-10).sum()))
    return result,rows


def interval(change,size):
    totals=np.add.reduceat(change,np.arange(0,len(change),size))
    counts=np.full(len(totals),size)
    counts[-1]=len(change)-(len(totals)-1)*size
    n=len(totals)
    rng=np.random.default_rng(20261216)
    samples=rng.multinomial(n,np.full(n,1/n),size=10000)
    return np.quantile((samples@totals)/(samples@counts),[.025,.975]).tolist()


if __name__=='__main__':
    assert os.environ['SLURM_JOB_ID']
    cfg=read(PLAN)
    result=read(OUT/'comparison.json')
    assert result['identity']['plan']==digest(PLAN)
    original=read(OUT/'original_audit.json')
    assert original['fit']['ids']==[f'd10-lr090_wd080@{i}' for i in IDS]
    old_snaps=[s for s in read(OLD/'complete.json')['snapshots'] if s['anchor'] in IDS]
    new_snaps=read(OUT/'cycle/progress.json')['snapshots']
    for row,s in zip(cfg['branches'],new_snaps,strict=True):
        assert all(s[k]==v for k,v in row.items())
        assert s['targets']==decay.U and s['updates']==21
        assert s['moments']['muon'] and s['moments']['adamw']
    ref,old_rows=audit(OLD,old_snaps,dict(cfg['reference'],weights=original['fit']['weights']))
    assert max(abs(old_rows-np.array(original['rows'])))<1e-8
    new,new_rows=audit(OUT/'cycle',new_snaps,result['score'])
    gain=old_rows-new_rows
    assert abs(gain.mean()-result['gain_nats'])<1e-8
    report=dict(job=os.environ['SLURM_JOB_ID'],reference=ref,new=new,
                gain_nats=float(gain.mean()),ppl_reduction_pct=100*(1-math.exp(-gain.mean())),
                paired_text_only_ci95={str(size):interval(gain,size) for size in (8,32)})
    print(report,flush=True)
    atomic_json(OUT/'audit.json',report)
