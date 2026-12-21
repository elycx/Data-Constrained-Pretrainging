"""Exhaustive calibration selection, followed by a single held-out validation pass."""
import argparse
import fcntl
import os
from pathlib import Path
import suffix_full as exp
from suffix import PRIOR, write, atomic_json, digest, read

ROOT=exp.ROOT
POOLS=('decay','joint64','joint')


def catalog():
    pairs=[key for role,tasks in [('branch',exp.TASKS),('stable',exp.STAGES)]
           for j in range(len(tasks)) for key in exp.pairs(role,j)]
    assert len(pairs)==len(set(pairs))==710
    ids={key:j for j,key in enumerate(pairs)}
    rows=[]
    for r in exp.ARMS:
        a,b,n,k=[r[key] for key in ('first','last','length','k')]
        assert b+n*k==180 and a==b-k+1
        branch=[ids[i,e] for i in range(a,b+1) for e in range(1,n+1)]
        for pool in POOLS:
            first_stable={'decay':b+1,'joint64':64,'joint':1}[pool]
            subset=branch+[ids[i,0] for i in range(first_stable,b+1)]
            assert len(branch)==n*k and subset==sorted(set(subset))
            assert all(pairs[i][0]<=b for i in subset)
            rows.append(dict(r,pool=pool,candidates=len(subset),subset=subset))
    assert len(rows)==585
    return pairs,rows


def score():
    import numpy as np
    import torch
    from ablation_score import blocks
    from audit import interval
    from cim_fine.cim_select import Fits
    assert exp.design()==read(exp.SPEC)
    assert torch.cuda.is_available() and 'H100' in torch.cuda.get_device_name()
    pairs,rows=catalog()
    packs=[exp.predictions(role,j) for role,tasks in [('branch',exp.TASKS),('stable',exp.STAGES)]
           for j in range(len(tasks))]
    assert [(s['anchor'],s['epoch']) for _,items in packs for s in items]==pairs
    stamp=dict(design=digest(exp.SPEC),source=digest(Path(__file__)),job=os.environ['SLURM_JOB_ID'],
               inputs=[digest(d/'complete.json') for d,items in packs])
    print('Reading',len(pairs),'calibration blocks',torch.cuda.get_device_name())
    ids=[f'A{i}-C{e}' for i,e in pairs]
    x=np.empty((len(ids),2097152),np.float32)
    for j,v in enumerate(blocks(packs,'calib')):
        x[j]=v
    assert j+1==len(ids)
    fits=Fits(x,ids,ROOT/'fits')
    del x
    assert fits.backend=='cuda'
    w=np.zeros((len(rows),len(pairs)))
    cycles=np.array([e for i,e in pairs])
    for j,r in enumerate(rows):
        subset=r.pop('subset')
        sol=fits.fit(subset)
        assert sol['ids']==[ids[i] for i in subset] and sol['gap']<=1e-7
        w[j,subset]=sol['weights']
        assert abs(w[j].sum()-1)<1e-9 and w[j].min()>=0
        mass=[float(w[j,cycles==e].sum()) for e in range(4)]
        r.update(calibration_nll=sol['loss'],gap=sol['gap'],active=int((w[j]>1e-10).sum()),
                 stable_mass=mass[0],cycle1_mass=mass[1],cycle2_mass=mass[2],cycle3_mass=mass[3])
        if (j+1)%15==0:
            print('CALIB',j+1,'of',len(rows),r['length'],r['k'],r['calibration_nll'])
    del fits
    torch.cuda.empty_cache()
    for j in range(0,len(rows),3):
        a,b,c=[r['calibration_nll'] for r in rows[j:j+3]]
        assert b<=a+1e-7 and c<=b+1e-7
    choices={}
    refs={}
    for n in PRIOR:
        for pool in POOLS:
            ix=[j for j,r in enumerate(rows) if r['length']==n and r['pool']==pool]
            key=f'L{n}_{pool}'
            choices[key]=min(ix,key=lambda j:(rows[j]['calibration_nll'],rows[j]['k']))
            refs[key]=next(j for j in ix if rows[j]['k']==PRIOR[n])
            assert len(ix)==180//(n+1)
            print('CHOICE',key,rows[choices[key]])
    # Freeze every K and mixture before touching the validation split.
    atomic_json(ROOT/'selection.json',dict(stamp=stamp,ids=ids,rows=rows,best=choices,refs=refs))
    with (ROOT/'weights.npy.tmp').open('wb') as f:
        np.save(f,w)
    (ROOT/'weights.npy.tmp').replace(ROOT/'weights.npy')
    val=torch.empty((len(ids),9998336),dtype=torch.float64,device='cuda')
    for j,v in enumerate(blocks(packs,'val')):
        val[j].copy_(torch.from_numpy(v))
        val[j].exp_()
        if (j+1)%100==0:
            print('VAL READ',j+1)
    assert j+1==len(ids)
    weights=torch.from_numpy(w).cuda()
    seq=torch.empty((len(rows),4882),dtype=torch.float64,device='cuda')
    for a in range(0,4882,32):
        b=min(a+32,4882)
        q=weights@val[:,a*2048:b*2048]
        seq[:,a:b]=-q.log_().view(len(rows),b-a,2048).mean(dim=2)
    seq=seq.cpu().numpy()
    assert np.isfinite(seq).all()
    for j,r in enumerate(rows):
        r['validation_nll']=float(seq[j].mean())
    selected={key:rows[j] for key,j in choices.items()}
    previous={key:rows[j] for key,j in refs.items()}
    contrasts=[]
    for key,j in choices.items():
        for base,idx in [('prior_K',refs[key]),('tuned_L1',choices['L1_'+rows[j]['pool']])]:
            change=seq[idx]-seq[j]
            lo,hi=interval(change,32)
            contrasts.append(dict(test=key,base=base,base_k=rows[idx]['k'],test_k=rows[j]['k'],
                                  nll_reduction=float(change.mean()),lo=lo,hi=hi))
    write(ROOT/'scores.csv',rows)
    write(ROOT/'selected.csv',list(selected.values()))
    write(ROOT/'contrasts.csv',contrasts)
    atomic_json(ROOT/'sequences.json',dict(best={key:seq[j].tolist() for key,j in choices.items()},
                                           prior={key:seq[j].tolist() for key,j in refs.items()}))
    atomic_json(ROOT/'summary.json',dict(stamp=stamp,selected=selected,previous=previous,
                                         contrasts=contrasts,max_gap=max(r['gap'] for r in rows)))
    for key,r in selected.items():
        print('RESULT',key,r['k'],r['first'],r['last'],r['validation_nll'])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['plan','score'])
    args=ap.parse_args()
    if args.mode=='plan':
        pairs,rows=catalog()
        print(len(pairs),'unique snapshots',len(rows),'fits')
        for n in PRIOR:
            candidates=[r for r in rows if r['length']==n]
            print(n,len(candidates)//3,'arms, max candidate count',max(r['candidates'] for r in candidates))
    else:
        assert os.environ['SLURM_JOB_ID']
        with (ROOT/'score.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (ROOT/'summary.json').exists():
                score()
            assert read(ROOT/'summary.json')['stamp']['design']==digest(exp.SPEC)
