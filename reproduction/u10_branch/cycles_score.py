"""Score prefixes of ONE set of 58 three-cycle trajectories on a CPU allocation."""
import argparse
import csv
import fcntl
import os
from pathlib import Path

from cycles import (old, ROOT, SPEC, IDS, TASKS, CYCLES, digest, design, read, check,
                    folder, atomic_json)
from length_score import pools


def plan():
    pairs=[(i,c) for i in IDS for c in CYCLES]+[(i,0) for i in old.STABLE_IDS]
    index={key:j for j,key in enumerate(pairs)}
    groups={}
    for n in CYCLES:
        local,arms=pools(n)
        for key,r in arms.items():
            subset=[index[local[j]] for j in r['subset']]
            assert len(subset)==r['candidates'] and subset==sorted(set(subset))
            assert all(pairs[j][1]<=n and pairs[j][0]<=r['last'] for j in subset)
            groups[f'L{n}_{key}']=dict(r,subset=subset)
    for n in CYCLES:
        for c in range(1,n+1):
            pool='ends' if c==n else f'epoch{c}'
            assert groups[f'L{n}_fixed58_{pool}']['subset']==groups[f'L{c}_fixed58_ends']['subset']
        for pool in ('decay','joint'):
            current=set(groups[f'L{n}_fixed58_{pool}']['subset'])
            if n>1:
                prev=set(groups[f'L{n-1}_fixed58_{pool}']['subset'])
                assert prev<current and len(current-prev)==58
    return pairs,groups


def inputs():
    packs=[(folder(j),check(j,read(folder(j)/'complete.json'))) for j in range(len(TASKS))]
    stable,snaps=old.predictions('stable')
    packs.append((stable,[dict(s,epoch=0) for s in snaps]))
    for d,rows in packs:
        for split in ('calib','val'):
            offset=0
            for s in rows:
                assert s[split]['offset']==offset
                offset+=s[split]['bytes']
            assert (d/f'{split}.f32.zst').stat().st_size==offset
    return packs


def write(name,rows):
    path=ROOT/name
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def score():
    import numpy as np
    from ablation_score import blocks
    from audit import interval
    from cim_fine.cim_select import Fits
    assert design()==read(SPEC)
    pairs,groups=plan()
    packs=inputs()
    snaps=[s for _,rows in packs for s in rows]
    assert [(s['anchor'],s['epoch']) for s in snaps]==pairs
    base=old.predictions('fixed100')[1]
    replay=[s for s in snaps if s['epoch']==1]
    assert [s['shuffle_seed'] for s in replay]==[s['shuffle_seed'] for s in base]
    replay_stats={split:dict(identical=sum(s[split]['sha256']==b[split]['sha256']
                   for s,b in zip(replay,base,strict=True)),
                   max_nll_diff=max(abs(s[split]['nll']-b[split]['nll']) for s,b in zip(replay,base,strict=True)))
                   for split in ('calib','val')}
    print('CYCLE 1 vs fixed100',replay_stats,flush=True)
    stamp=dict(design=digest(SPEC),source=digest(Path(__file__)),job=os.environ['SLURM_JOB_ID'],
               inputs=[digest(d/'complete.json') for d,_ in packs])
    ids=[f'A{a}-C{c}' for a,c in pairs]
    matrix=np.stack(list(blocks(packs,'calib')))
    assert matrix.shape==(233,2097152)
    fits=Fits(matrix,ids,ROOT/'fits')
    assert fits.backend=='cpu'
    del matrix
    solutions={}
    weights={}
    cycle=np.asarray([e for a,e in pairs])
    for label,r in groups.items():
        subset=tuple(r.pop('subset'))
        if subset not in solutions:
            sol=fits.fit(list(subset))
            assert sol['gap']<=1e-7 and sol['ids']==[ids[i] for i in subset]
            w=np.zeros(len(ids))
            w[list(subset)]=sol['weights']
            assert abs(w.sum()-1)<1e-9 and min(w)>=0.
            solutions[subset]=(sol,w)
        sol,w=solutions[subset]
        mass=[float(w[cycle==e].sum()) for e in range(4)]
        r.update(calibration_nll=sol['loss'],gap=sol['gap'],active=int((w>1e-10).sum()),
                 stable_mass=mass[0],cycle1_mass=mass[1],cycle2_mass=mass[2],cycle3_mass=mass[3])
        weights[label]=w
        print('CALIB',label,sol['loss'],mass,flush=True)
    del fits
    for n in CYCLES:
        for recipe in ('fixed58','matched'):
            a,b,c=[groups[f'L{n}_{recipe}_{key}']['calibration_nll'] for key in ('ends','decay','joint')]
            assert b<=a+1e-7 and c<=b+1e-7
        if n>1:
            for key in ('decay','joint'):
                assert groups[f'L{n}_fixed58_{key}']['calibration_nll']<=groups[f'L{n-1}_fixed58_{key}']['calibration_nll']+1e-7
    unique={id(w):j for j,(_,w) in enumerate(solutions.values())}
    mix=np.zeros((len(unique),9998336))
    for i,v in enumerate(blocks(packs,'val')):
        assert len(v)==mix.shape[1]
        p=np.exp(v.astype(np.float64))
        for m,(_,w) in zip(mix,solutions.values(),strict=True):
            if w[i]>0:
                m+=w[i]*p
    rows=-np.log(mix).reshape(len(unique),4882,2048).mean(axis=2)
    assert np.isfinite(rows).all()
    vectors={}
    for label,r in groups.items():
        v=rows[unique[id(weights[label])]]
        r['validation_nll']=float(v.mean())
        vectors[label]=v
        print('VAL',label,r['validation_nll'],flush=True)
    comparisons=[]
    for recipe in ('fixed58','matched'):
        for a,b in ((1,2),(1,3),(2,3)):
            for key in ('ends','decay','joint'):
                change=vectors[f'L{a}_{recipe}_{key}']-vectors[f'L{b}_{recipe}_{key}']
                lo,hi=interval(change,32)
                comparisons.append(dict(recipe=recipe,pool=key,base=a,test=b,
                                        nll_reduction=float(change.mean()),lo=lo,hi=hi))
    members=[dict(anchor=s['anchor'],cycle=s['epoch'],role=s['role'],shuffle_seed=s.get('shuffle_seed'),
                  calibration_nll=s['calib']['nll'],validation_nll=s['val']['nll'],
                  **{k:float(w[i]) for k,w in weights.items()}) for i,s in enumerate(snaps)]
    write('snapshots.csv',members)
    write('scores.csv',list(groups.values()))
    write('contrasts.csv',comparisons)
    atomic_json(ROOT/'sequences.json',{k:v.tolist() for k,v in vectors.items()})
    atomic_json(ROOT/'summary.json',dict(stamp=stamp,replay=replay_stats,unique_fits=len(unique),
                                        results=groups,comparisons=comparisons))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['plan','score'])
    args=ap.parse_args()
    if args.mode=='plan':
        pairs,groups=plan()
        print(len(pairs),'unique snapshots,',len(groups),'pools,',
              len({tuple(r['subset']) for r in groups.values()}),'distinct fits')
        for label,r in groups.items():
            if label.endswith('joint'):
                print(label,r['first'],r['last'],r['candidates'],r['flops'])
    else:
        assert os.environ['SLURM_JOB_ID']
        with (ROOT/'score.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (ROOT/'summary.json').exists():
                score()
            assert read(ROOT/'summary.json')['stamp']['design']==digest(SPEC)
