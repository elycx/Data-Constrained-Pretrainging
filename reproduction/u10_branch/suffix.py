"""Fixed-compute search across consecutive branch anchors and all cycle snapshots."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import cycles
from cycles import BASE, OUT, read, digest, atomic_json
from cycles_score import inputs

ROOT=OUT/'suffix'
PRIOR={1:58,2:29,3:20}


def arms(n):
    p=read(BASE)
    E=p['rows_per_epoch']
    whole,lead=divmod(p['rows'],E)
    assert lead==p['leading'] and whole==180 and n in PRIOR
    for k in range(1,whole//(n+1)+1):
        last=whole-n*k
        first=last-k+1
        trunk=lead+last*E
        assert first>=1 and (trunk+n*k*E)*p['arch']['row_flops']==p['actual_flops']
        yield dict(length=n,k=k,first=first,last=last,trunk_epochs=trunk/E,
                   suffix_pct=100*k*E/trunk,flops=p['actual_flops'])


def selection(n,packs,ks):
    keys=[(s['anchor'],s['epoch']) for _,items in packs for s in items]
    assert len(keys)==len(set(keys))
    have=set(keys)
    groups=[]
    for r in arms(n):
        k=r['k']
        if ks and k not in ks:
            continue
        branch={(i,e) for i in range(r['first'],r['last']+1) for e in range(1,n+1)}
        if not branch<=have:
            continue
        # Use every recorded stable point up to the last allowed anchor.
        stable={(i,0) for i,e in keys if not e and i<=r['last']}
        assert stable
        for pool,subset in [('decay',branch),('joint',branch|stable)]:
            groups.append(dict(r,pool=pool,candidates=len(subset),keys=subset))
    assert groups and (not ks or set(ks)=={r['k'] for r in groups})
    needed=set.union(*(g['keys'] for g in groups))
    filtered=[(d,[s for s in items if (s['anchor'],s['epoch']) in needed]) for d,items in packs]
    keys=[k for k in keys if k in needed]
    for r in groups:
        sub=r.pop('keys')
        r['subset']=[i for i,key in enumerate(keys) if key in sub]
        assert len(r['subset'])==r['candidates']
    return filtered,keys,groups


def write(path,rows):
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def evaluate(dest,packs,keys,groups,stamp):
    import numpy as np
    from ablation_score import blocks
    from cim_fine.cim_select import Fits
    ids=[f'A{a}-C{c}' for a,c in keys]
    matrix=np.stack(list(blocks(packs,'calib')))
    assert matrix.shape==(len(ids),2097152)
    fits=Fits(matrix,ids,dest/'fits')
    del matrix
    w=np.zeros((len(groups),len(keys)))
    for j,r in enumerate(groups):
        sub=r.pop('subset')
        sol=fits.fit(sub)
        assert sol['gap']<=1e-7 and sol['ids']==[ids[i] for i in sub]
        w[j,sub]=sol['weights']
        assert min(w[j])>=0 and abs(w[j].sum()-1)<1e-9
        r.update(calibration_nll=sol['loss'],gap=sol['gap'],active=int((w[j]>1e-10).sum()),
                 stable_mass=float(sum(w[j,i] for i,(_,c) in enumerate(keys) if not c)))
        print('CALIB',r['length'],r['k'],r['pool'],r['calibration_nll'],flush=True)
    del fits
    best={p:min((j for j,r in enumerate(groups) if r['pool']==p),
                key=lambda j:(groups[j]['calibration_nll'],groups[j]['k'])) for p in ['decay','joint']}
    for a,b in zip(groups[::2],groups[1::2],strict=True):
        assert a['k']==b['k'] and b['calibration_nll']<=a['calibration_nll']+1e-7
    atomic_json(dest/'selection.json',dict(stamp=stamp,ids=ids,weights=w.tolist(),best=best,groups=groups))
    # Stream the held-out token probabilities only after fixing all weights and K.
    size=9998336
    mix=np.zeros((len(groups),size))
    for i,v in enumerate(blocks(packs,'val')):
        assert len(v)==size
        p=np.exp(v.astype(np.float64))
        for j in np.flatnonzero(w[:,i]>0):
            mix[j]+=w[j,i]*p
    np.log(mix,out=mix)
    rows=-mix.reshape(len(groups),4882,2048).mean(axis=2)
    assert np.isfinite(rows).all()
    for j,r in enumerate(groups):
        r['validation_nll']=float(rows[j].mean())
        if r['k']==PRIOR[r['length']] and dest.parent.name=='existing':
            prior=read(cycles.ROOT/'summary.json')['results'][f"L{r['length']}_matched_{r['pool']}"]
            for m in ['calibration_nll','validation_nll']:
                assert abs(prior[m]-r[m])<1e-8
    write(dest/'scores.csv',groups)
    atomic_json(dest/'sequences.json',{f"{r['pool']}_{r['k']}":rows[j].tolist() for j,r in enumerate(groups)})
    chosen={key:groups[j] for key,j in best.items()}
    print('SELECTED',chosen,flush=True)
    atomic_json(dest/'summary.json',dict(stamp=stamp,selected=chosen,results=groups))


def run(mode,n,packs,stage,ks=None):
    data,keys,groups=selection(n,packs,ks)
    print(stage,n,[r['k'] for r in groups[::2]],len(keys),'snapshots',flush=True)
    if mode=='plan':
        return
    assert os.environ['SLURM_JOB_ID']
    dest=ROOT/stage/f'L{n}'
    dest.mkdir(parents=True,exist_ok=True)
    stamp=dict(source=digest(Path(__file__)),cycle_design=digest(cycles.SPEC),
               inputs=[digest(d/'complete.json') for d,_ in data],
               ks=[r['k'] for r in groups[::2]],length=n)
    with (dest/'score.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (dest/'summary.json').exists():
            evaluate(dest,data,keys,groups,stamp)
        assert read(dest/'summary.json')['stamp']==stamp


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['plan','existing'])
    args=ap.parse_args()
    assert cycles.design()==read(cycles.SPEC)
    for n in ([1,2,3] if args.mode=='plan' else [int(os.environ['SLURM_ARRAY_TASK_ID'])]):
        run(args.mode,n,inputs(),'existing')
