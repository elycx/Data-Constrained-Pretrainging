"""CPU calibration fits and paired held-out scores, one independent cell per job."""
import fcntl
import os
from pathlib import Path
import numpy as np

from ablation import CELLS, ROOT, SPEC, OUT, predictions, design, digest, read, atomic_json
from audit import load
from cim_fine.cim_select import Fits


def blocks(packs, split):
    for folder,snaps in packs:
        with (folder/f'{split}.f32.zst').open('rb') as f:
            for snap in snaps:
                yield load(f,snap[split])


def evaluate(label, dest):
    assert design()==read(SPEC)
    packs=[predictions(label), predictions('stable')]
    snaps=[s for _,items in packs for s in items]
    for s,old in zip(snaps[:58],predictions('shift50')[1],strict=True):
        assert s['role']=='end' and s['anchor']==old['anchor']
        assert s['shuffle_seed']==old['shuffle_seed'] and s['moments']==old['moments']
        assert s['targets']==old['targets']==10**7 and s['updates']==21
        assert s['shift']==(old['shift'] if CELLS[label]['shifted'] else 0)
        assert s.get('retain',.5)==CELLS[label]['retain']
    assert all(s['role']=='stable' for s in snaps[58:])
    assert len(snaps)==117 and snaps[58]['anchor']==64
    ids=[f"{label}-{s['role']}-{s['anchor']}" for s in snaps]
    groups={'decay58':list(range(58)), 'joint116':[*range(58),*range(59,117)],
            'all117':list(range(117))}
    if label=='shift50':
        groups.update(stable58=list(range(59,117)),stable59=list(range(58,117)))
    stamp=dict(design=digest(SPEC),source=digest(Path(__file__)),job=os.environ['SLURM_JOB_ID'],
               inputs=[digest(folder/('progress.json' if folder==OUT/'cycle' else 'complete.json'))
                       for folder,_ in packs])
    matrix=np.stack(list(blocks(packs,'calib')))
    assert matrix.shape==(117,2097152)
    fits=Fits(matrix,ids,dest/'fits')
    assert fits.backend=='cpu'
    del matrix
    weights=[]
    results={}
    for key,subset in groups.items():
        sol=fits.fit(subset)
        assert sol['gap']<=1e-7 and sol['ids']==[ids[i] for i in subset]
        w=np.zeros(117)
        w[subset]=sol['weights']
        assert abs(w.sum()-1)<1e-9 and min(w)>=0.
        active=w>1e-10
        results[key]=dict(k=len(subset), active=int(active.sum()), stable_active=int(active[58:].sum()),
                          stable_mass=float(w[58:].sum()), extra_mass=float(w[58]),
                          calibration_nll=sol['loss'],gap=sol['gap'], weights=w.tolist())
        eq=np.zeros(117)
        eq[subset]=1/len(subset)
        weights.extend([w,eq])
        print('CALIBRATION',key,sol['loss'],'stable mass',w[58:].sum(),flush=True)
    del fits
    assert results['joint116']['calibration_nll']<=results['decay58']['calibration_nll']+1e-7
    assert results['all117']['calibration_nll']<=results['joint116']['calibration_nll']+1e-7
    # Accumulate the weighted and equal-weight mixtures in a single pass over val.
    mixtures=np.zeros((len(weights),9998336))
    for i,v in enumerate(blocks(packs,'val')):
        p=np.exp(v.astype(np.float64))
        for destrow,w in zip(mixtures,weights,strict=True):
            if w[i]>0:
                destrow+=p*w[i]
    rows=-np.log(mixtures).reshape(len(weights),4882,2048).mean(axis=2)
    assert np.isfinite(rows).all()
    members=np.array([s['val']['nll'] for s in snaps])
    per_seq={}
    for j,(key,r) in enumerate(results.items()):
        w=weights[j*2]
        nll=float(rows[2*j].mean())
        avg=float(w@members)
        r.update(validation_nll=nll,weighted_member_nll=avg,ensemble_gain=avg-nll,
                 equal_nll=float(rows[2*j+1].mean()),ppl=float(np.exp(nll)))
        per_seq[key]=rows[2*j].tolist()
        print('VAL',label,key,nll,'equal',r['equal_nll'],flush=True)
    if label=='shift50':
        assert abs(results['decay58']['validation_nll']-read(OUT/'comparison.json')['score']['validation_nll'])<1e-6
    atomic_json(dest/'sequences.json',per_seq)
    atomic_json(dest/'score.json',dict(stamp=stamp,cell=label,ids=ids,results=results))


if __name__=='__main__':
    name=list(CELLS)[int(os.environ['SLURM_ARRAY_TASK_ID'])]
    dest=ROOT/'scores'/name
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/'score.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (dest/'score.json').exists():
            evaluate(name,dest)
        else:
            assert read(dest/'score.json')['stamp']['design']==digest(SPEC)
