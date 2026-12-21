"""Fit each length separately. All selections use calibration only."""
import argparse
import csv
import fcntl
import os
from pathlib import Path

from length import (old, ROOT, SPEC, BASE, IDS, TASKS, E, digest, design, read, check,
                    folder, atomic_json)


def inputs(n):
    packs=[]
    if n==1:
        dest,snaps=old.predictions('fixed100')
        packs.append((dest,[dict(s,epoch=1,length=1) for s in snaps]))
    else:
        for j,(length,anchors) in enumerate(TASKS):
            if length==n:
                dest=folder(j)
                packs.append((dest,check(j,read(dest/'complete.json'))))
    dest,snaps=old.predictions('stable')
    packs.append((dest,[dict(s,epoch=0) for s in snaps]))
    for dest,items in packs:
        for split in ('calib','val'):
            off=0
            for s in items:
                assert s[split]['offset']==off
                off+=s[split]['bytes']
            assert (dest/f'{split}.f32.zst').stat().st_size==off
    return packs


def pools(n):
    p=read(BASE)
    pairs=[(a,e) for a in IDS for e in range(1,n+1)]+[(a,0) for a in old.STABLE_IDS]
    groups={}
    # For equal compute, use the latest available contiguous suffix that
    # exhausts the original row budget. No future stable predictions enter.
    for recipe,k in [('fixed58',58),('matched',{1:58,2:29,3:20}[n])]:
        last=IDS.stop-1 if recipe=='fixed58' else (p['rows']-p['leading'])//E-n*k
        first=last-k+1
        assert first in IDS and last in IDS
        cost=(p['leading']+(last+n*k)*E)*p['arch']['row_flops']
        if recipe=='matched':
            assert cost==p['actual_flops']
        def add(label,subset):
            groups[recipe+'_'+label]=dict(recipe=recipe,pool=label,length=n,branches=k,
                first=first,last=last,flops=cost,candidates=len(subset),subset=subset)
        branch=[i for i,(a,e) in enumerate(pairs) if first<=a<=last and e]
        stable=[i for i,(a,e) in enumerate(pairs) if a<=last and not e]
        assert len(branch)==n*k and len(stable)==last-63
        for e in range(1,n+1):
            add('ends' if e==n else f'epoch{e}',[i for i in branch if pairs[i][1]==e])
        add('decay',branch)
        add('joint',branch+stable)
    return pairs,groups


def evaluate(n,dest):
    import numpy as np
    from ablation_score import blocks
    from cim_fine.cim_select import Fits
    assert design()==read(SPEC)
    packs=inputs(n)
    pairs,groups=pools(n)
    snaps=[s for _,items in packs for s in items]
    assert [(s['anchor'],s['epoch']) for s in snaps]==pairs
    ids=[f'L{n}-A{a}-E{e}' for a,e in pairs]
    stamp=dict(design=digest(SPEC),source=digest(Path(__file__)),job=os.environ['SLURM_JOB_ID'],
               inputs=[digest(d/'complete.json') for d,_ in packs])
    matrix=np.stack(list(blocks(packs,'calib')))
    assert matrix.shape==(len(ids),2097152)
    fits=Fits(matrix,ids,dest/'fits')
    assert fits.backend=='cpu'
    del matrix
    weights=[]
    epochs=np.array([e for a,e in pairs])
    for label,r in groups.items():
        subset=r.pop('subset')
        sol=fits.fit(subset)
        assert sol['gap']<=1e-7 and sol['ids']==[ids[i] for i in subset]
        w=np.zeros(len(ids))
        w[subset]=sol['weights']
        assert abs(w.sum()-1)<1e-9 and min(w)>=0
        mass=[float(w[epochs==e].sum()) for e in range(4)]
        r.update(calibration_nll=sol['loss'],gap=sol['gap'],active=int((w>1e-10).sum()),
                 stable_mass=mass[0],epoch1_mass=mass[1],epoch2_mass=mass[2],epoch3_mass=mass[3])
        weights.append(w)
        print('CALIB',label,sol['loss'],mass,flush=True)
    del fits
    for recipe in ['fixed58','matched']:
        end,all_dec,joint=[groups[recipe+'_'+pool]['calibration_nll'] for pool in ('ends','decay','joint')]
        assert all_dec<=end+1e-7 and joint<=all_dec+1e-7
    mix=np.zeros((len(groups),9998336))
    for i,v in enumerate(blocks(packs,'val')):
        assert len(v)==mix.shape[1]
        p=np.exp(v.astype(np.float64))
        for m,w in zip(mix,weights,strict=True):
            if w[i]>0:
                m+=w[i]*p
    rows=-np.log(mix).reshape(len(groups),4882,2048).mean(axis=2)
    assert np.isfinite(rows).all()
    for j,(label,r) in enumerate(groups.items()):
        r.update(validation_nll=float(rows[j].mean()))
        print('VAL',label,r['validation_nll'],flush=True)
    if n==1:
        prev=read(old.ROOT/'scores/fixed100/score.json')['results']
        for key,oldkey in [('ends','decay58'),('joint','all117')]:
            assert abs(groups['fixed58_'+key]['validation_nll']-prev[oldkey]['validation_nll'])<1e-8
    members=[dict(length=n,anchor=s['anchor'],epoch=s['epoch'],role=s['role'],
                  shuffle_seed=s.get('shuffle_seed'),calibration_nll=s['calib']['nll'],
                  validation_nll=s['val']['nll'],**{k:float(w[i]) for k,w in zip(groups,weights,strict=True)})
             for i,s in enumerate(snaps)]
    atomic_json(dest/'sequences.json',dict(zip(groups,rows.tolist(),strict=True)))
    atomic_json(dest/'score.json',dict(stamp=stamp,results=groups,members=members))


def write(name,rows):
    path=ROOT/name
    tmp=path.with_suffix('.tmp')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def report():
    import numpy as np
    from audit import interval
    results=[]
    members=[]
    vectors={}
    for n in (1,2,3):
        dest=ROOT/'scores'/str(n)
        obj=read(dest/'score.json')
        assert obj['stamp']['design']==digest(SPEC)
        assert obj['stamp']['inputs']==[digest(d/'complete.json') for d,_ in inputs(n)]
        seq=read(dest/'sequences.json')
        for label,r in obj['results'].items():
            v=np.asarray(seq[label])
            assert len(v)==4882 and abs(v.mean()-r['validation_nll'])<1e-10
            vectors[n,label]=v
            results.append(r)
            print(label,n,r['candidates'],r['validation_nll'])
        members.extend(obj['members'])
    comparisons=[]
    for recipe in ('fixed58','matched'):
        for n in (2,3):
            def compare(a,b):
                change=vectors[a[0],recipe+'_'+a[1]]-vectors[b[0],recipe+'_'+b[1]]
                lo,hi=interval(change,32)
                comparisons.append(dict(recipe=recipe,base=f'L{a[0]}_{a[1]}',test=f'L{b[0]}_{b[1]}',
                                        nll_reduction=float(change.mean()),lo=lo,hi=hi))
            for key in ('ends','decay','joint'):
                compare((1,key),(n,key))
                if n==3:
                    compare((2,key),(3,key))
            compare((n,'ends'),(n,'decay'))
            compare((n,'decay'),(n,'joint'))
    write('scores.csv',results)
    write('snapshots.csv',members)
    write('contrasts.csv',comparisons)
    atomic_json(ROOT/'summary.json',dict(design=digest(SPEC),results=results,comparisons=comparisons))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('plan','score','report'))
    ap.add_argument('length',type=int,nargs='?',choices=(1,2,3))
    args=ap.parse_args()
    if args.mode=='plan':
        for n in (1,2,3):
            for k,r in pools(n)[1].items():
                print(n,k,r['first'],r['last'],r['candidates'],r['flops'])
    elif args.mode=='score':
        assert os.environ['SLURM_JOB_ID']
        dest=ROOT/'scores'/str(args.length)
        dest.mkdir(parents=True,exist_ok=True)
        with (dest/'score.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (dest/'score.json').exists():
                evaluate(args.length,dest)
            assert read(dest/'score.json')['stamp']['design']==digest(SPEC)
    else:
        assert os.environ['SLURM_JOB_ID']
        report()
