"""Only launch the 1..10 shared-prefix comparison when tuned L3 wins on calibration."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
from unittest.mock import patch

import suffix_full as base
from suffix import atomic_json, digest, read, write

ROOT=base.ROOT.parent/'extension'
SPEC=ROOT/'design.json'
STORE=base.BULK/'suffix_extension10'
STAGES=[list(range(a,min(a+30,180))) for a in range(1,180,30)]
TASKS=[part for stage in STAGES for part in (stage[:15],stage[15:])]
LENGTHS=range(1,11)
POOLS=('decay','joint64','joint')
SCRIPT='reproduction/u10_branch/suffix_extend.sh'
WRAPPER='/cfs/software/slurm/session.sbatch'


def grid():
    p=read(base.BASE)
    E=p['rows_per_epoch']
    for n in LENGTHS:
        for k in range(1,180//(n+1)+1):
            last=180-n*k
            first=last-k+1
            trunk=p['leading']+last*E
            assert first>=1 and (trunk+n*k*E)*p['arch']['row_flops']==p['actual_flops']
            yield dict(length=n,k=k,first=first,last=last,trunk_epochs=trunk/E,
                       suffix_pct=100*k*E/trunk,flops=p['actual_flops'])


ARMS=list(grid())
DEPTH={i:max(r['length'] for r in ARMS if r['first']<=i<=r['last']) for i in range(1,180)}


def context():
    # Reuse the verified training loop in a separate output and checkpoint namespace.
    return patch.multiple(base,ROOT=ROOT,SPEC=SPEC,STORE=STORE,STAGES=STAGES,TASKS=TASKS,
                          KEEP={s[-1] for s in STAGES},DEPTH=DEPTH,ARMS=ARMS)


def design():
    p=read(base.BASE)
    assert ARMS[:195]==base.ARMS and len(ARMS)==362
    assert len({10000001+2*(i+(e-1)*1000) for i,d in DEPTH.items()
                for e in range(1,d+1)})==sum(DEPTH.values())==1669
    with context():
        assert [i for part in TASKS for i in part]==list(range(1,180))
        assert sum(len(base.pairs('branch',j)) for j in range(12))==1669
        assert all(i in STAGES[j//2] for j,t in enumerate(TASKS) for i in t)
    return dict(parent=digest(base.SPEC),rule='strict minimum of tuned joint calibration NLL at L3',
                stages=STAGES,tasks=TASKS,arms=ARMS,depth={str(k):v for k,v in DEPTH.items()},
                train_flops=(p['leading']+(179+sum(DEPTH.values()))*p['rows_per_epoch'])*p['arch']['row_flops'],
                sources={s:digest(base.SRC/s) for s in ('suffix_extend.py','suffix_extend.sh',
                        'suffix_full.py','suffix_score.py','suffix.py','cycles.py','decay.py','ablation.py')})


def decision(rows):
    # Use only the frozen calibration table. No validation metric enters the gate.
    winners=[]
    for n in (1,2,3):
        sub=[r for r in rows if r['length']==n and r['pool']=='joint']
        assert sorted(r['k'] for r in sub)==list(range(1,180//(n+1)+1))
        assert all(math.isfinite(r['calibration_nll']) and 0<=r['gap']<=1e-7 for r in sub)
        best=min(sub,key=lambda r:(r['calibration_nll'],r['k']))
        winners.append({k:best[k] for k in ('length','k','calibration_nll')})
    a,b,c=[r['calibration_nll'] for r in winners]
    return dict(extend=c<min(a,b),winners=winners)


def verify_gate():
    for losses,expected in [([3.,2.,1.],True),([1.,3.,2.],False),([3.,1.,2.],False),([1.,2.,1.],False)]:
        rows=[dict(r,pool='joint',gap=0.,calibration_nll=losses[r['length']-1]+abs(r['k']-6)*.01)
              for r in base.ARMS]
        ans=decision(rows)
        assert ans['extend']==expected and all(r['k']==6 for r in ans['winners'])


def control():
    result=read(base.ROOT/'summary.json')
    frozen=read(base.ROOT/'selection.json')
    assert frozen['stamp']==result['stamp'] and result['stamp']['design']==digest(base.SPEC)
    assert result['stamp']['source']==digest(base.SRC/'suffix_score.py')
    answer=decision(frozen['rows'])
    for item in answer['winners']:
        row=result['selected'][f"L{item['length']}_joint"]
        assert all(item[k]==row[k] for k in item)
    return dict(answer,selection=digest(base.ROOT/'selection.json'),parent_summary=digest(base.ROOT/'summary.json'),
                design=digest(SPEC))


def command(name,time,mem,action,deps=(),indices=None):
    cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c8','--mem='+mem,'--gres=gpu:h100:1',
         '--no-requeue','-t',time,'-J','suf10-'+name]
    if deps:
        cmd+=['--dependency=afterok:'+':'.join(deps),'--kill-on-invalid-dep=yes']
    if indices:
        cmd+=['--array='+indices,'-o','slurm-%A_%a.out']
    else:
        cmd+=['-o','slurm-%j.out']
    return cmd+[WRAPPER,'bash',SCRIPT]+action


def graph(submit):
    mains=[]
    forks=[]
    for j in range(len(STAGES)):
        # Keep at most two stages of temporary weights on disk.
        deps=mains[-1:]+(forks[j-2:j-1] if j>=2 else [])
        mains.append(submit(f'main{j}',command(f'main{j}','00:50:00','64G',['stable',str(j)],deps)))
        forks.append(submit(f'fork{j}',command(f'fork{j}','02:40:00','64G',['branch'],
                                               mains[-1:],f'{2*j}-{2*j+1}')))
    return submit('score',command('score','03:00:00','160G',['score'],forks))


def gate():
    answer=control()
    path=ROOT/'decision.json'
    if path.exists():
        assert read(path)==answer
    else:
        atomic_json(path,answer)
    print('DECISION',answer)
    if not answer['extend']:
        print('No extension required.')
        return
    journal=ROOT/'submitted.json'
    jobs=read(journal) if journal.exists() else {}
    def submit(label,cmd):
        if label in jobs:
            assert jobs[label]['command']==cmd
            return jobs[label]['id']
        env={k:v for k,v in os.environ.items() if not k.startswith(('SBATCH_','SLURM_','SRUN_'))}
        out=subprocess.check_output(cmd,text=True,env=env).strip()
        job=re.search(r'Submitted batch job (\d+)',out)[1]
        jobs[label]=dict(id=job,command=cmd)
        atomic_json(journal,jobs)
        with (ROOT/'jobs.txt').open('a') as f:
            print(shlex.join(cmd),out,sep='\n',file=f)
        print(label,out)
        return job
    print('Final comparison job',graph(submit))


def train(role,j):
    with context():
        for folder in ('boundaries','temporary'):
            (STORE/folder).mkdir(parents=True,exist_ok=True)
        d=STORE/f'{role}{j}'
        d.mkdir(exist_ok=True)
        with (d/'run.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (d/'complete.json').exists():
                base.train(role,j,d)
            _,rows=base.predictions(role,j)
            atomic_json(ROOT/f'{role}{j}.json',read(d/'complete.json'))
            if role=='branch':
                for i in TASKS[j]:
                    if i not in base.KEEP:
                        base.state_file(i).unlink(missing_ok=True)
            print('COMPLETE',role,j,len(rows))


def catalog():
    with context():
        pairs=[key for role,tasks in [('branch',TASKS),('stable',STAGES)]
               for j in range(len(tasks)) for key in base.pairs(role,j)]
    assert len(pairs)==len(set(pairs))==1848
    ids={key:j for j,key in enumerate(pairs)}
    rows=[]
    for arm in ARMS:
        a,b,n,k=[arm[key] for key in ('first','last','length','k')]
        branch=[ids[i,e] for i in range(a,b+1) for e in range(1,n+1)]
        for pool in POOLS:
            start={'decay':b+1,'joint64':64,'joint':1}[pool]
            sub=branch+[ids[i,0] for i in range(start,b+1)]
            assert len(branch)==n*k and sub==sorted(set(sub)) and max(pairs[i][0] for i in sub)==b
            assert len(sub)<=180 and (pool!='joint' or len(sub)==180)
            rows.append(dict(arm,pool=pool,candidates=len(sub),subset=sub))
    return pairs,rows


def score():
    import numpy as np
    import torch
    from ablation_score import blocks
    from audit import interval
    from cim_fine.cim_select import Fits
    assert torch.cuda.is_available() and 'H100' in torch.cuda.get_device_name()
    pairs,rows=catalog()
    with context():
        packs=[base.predictions(role,j) for role,tasks in [('branch',TASKS),('stable',STAGES)]
               for j in range(len(tasks))]
    assert [(s['anchor'],s['epoch']) for _,items in packs for s in items]==pairs
    ids=[f'A{i}-C{e}' for i,e in pairs]
    x=np.empty((len(ids),2097152),np.float32)
    for j,v in enumerate(blocks(packs,'calib')):
        x[j]=v
    assert j+1==len(ids)
    fits=Fits(x,ids,ROOT/'fits')
    del x
    assert fits.backend=='cuda'
    w=np.zeros((len(rows),len(pairs)))
    cycle=np.asarray([e for i,e in pairs])
    for j,r in enumerate(rows):
        subset=r.pop('subset')
        sol=fits.fit(subset)
        assert sol['ids']==[ids[i] for i in subset] and sol['gap']<=1e-7
        w[j,subset]=sol['weights']
        assert abs(w[j].sum()-1)<1e-9 and min(w[j])>=0
        mass=np.bincount(cycle,weights=w[j],minlength=11)
        r.update(calibration_nll=sol['loss'],gap=sol['gap'],active=int((w[j]>1e-10).sum()),
                 stable_mass=float(mass[0]),**{f'cycle{e}_mass':float(mass[e]) for e in LENGTHS})
        if (j+1)%15==0:
            print('CALIB',j+1,len(rows),r['length'],r['k'],r['calibration_nll'])
    del fits
    torch.cuda.empty_cache()
    for j in range(0,len(rows),3):
        a,b,c=[r['calibration_nll'] for r in rows[j:j+3]]
        assert b<=a+1e-7 and c<=b+1e-7
    chosen={}
    for n in LENGTHS:
        for pool in POOLS:
            ix=[j for j,r in enumerate(rows) if r['length']==n and r['pool']==pool]
            assert len(ix)==180//(n+1)
            chosen[f'L{n}_{pool}']=min(ix,key=lambda j:(rows[j]['calibration_nll'],rows[j]['k']))
    winner=min(LENGTHS,key=lambda n:(rows[chosen[f'L{n}_joint']]['calibration_nll'],n))
    atomic_json(ROOT/'selection.json',dict(design=digest(SPEC),ids=ids,chosen=chosen,winner=winner))
    write(ROOT/'calibration.csv',rows)
    weights=w[list(chosen.values())]
    with (ROOT/'selected_weights.npy').open('wb') as f:
        np.save(f,weights)
    # Stream only the validation snapshots receiving nonzero selected weight.
    keep={pairs[i] for i in np.flatnonzero(weights.max(axis=0)>0)}
    packs=[(d,[s for s in items if (s['anchor'],s['epoch']) in keep]) for d,items in packs]
    weights=torch.from_numpy(weights[:,[p in keep for p in pairs]].copy()).cuda()
    mix=torch.zeros((len(chosen),9998336),dtype=torch.float64,device='cuda')
    buf=torch.empty((24,9998336),dtype=torch.float64,device='cuda')
    for j,v in enumerate(blocks(packs,'val')):
        buf[j%24].copy_(torch.from_numpy(v))
        if j%24==23 or j+1==len(keep):
            start=j-j%24
            mix.addmm_(weights[:,start:j+1],buf[:j-start+1].exp_())
    assert j+1==len(keep)
    seq=-mix.log_().reshape(len(chosen),4882,2048).mean(dim=2).cpu().numpy()
    assert np.isfinite(seq).all()
    selected={key:dict(rows[ix],validation_nll=float(seq[j].mean()))
              for j,(key,ix) in enumerate(chosen.items())}
    vec=dict(zip(chosen,seq,strict=True))
    comparisons=[]
    for n in LENGTHS:
        r=selected[f'L{n}_joint']
        change=vec['L3_joint']-vec[f'L{n}_joint']
        lo,hi=interval(change,32)
        comparisons.append(dict(length=n,k=r['k'],first=r['first'],last=r['last'],
            suffix_pct=r['suffix_pct'],calibration_nll=r['calibration_nll'],validation_nll=r['validation_nll'],
            gain_vs_3=float(change.mean()),lo=lo,hi=hi))
        print('RESULT',comparisons[-1])
    write(ROOT/'selected.csv',list(selected.values()))
    write(ROOT/'comparison.csv',comparisons)
    atomic_json(ROOT/'summary.json',dict(design=digest(SPEC),job=os.environ['SLURM_JOB_ID'],
                winner=winner,selected=selected,comparison=comparisons))


def tests():
    verify_gate()
    pairs,rows=catalog()
    assert len(rows)==1086
    commands=[]
    def record(label,cmd):
        commands.append(cmd)
        return str(10000+len(commands))
    assert graph(record)=='10013'
    assert '--dependency=afterok:10001' in commands[1]
    assert '--dependency=afterok:10003:10002' in commands[4]
    assert '--dependency=afterok:10002:10004:10006:10008:10010:10012' in commands[-1]
    print('PASS gate, ties, tasks, dependencies, coverage, subsets and equal costs')
    print('K counts',[180//(n+1) for n in LENGTHS],'snapshots',len(pairs),'fits',len(rows))
    return commands


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('plan','smoke','gate','stable','branch','score'))
    ap.add_argument('stage',nargs='?',type=int,choices=range(6))
    args=ap.parse_args()
    cfg=design()
    if args.mode=='plan' and not SPEC.exists():
        assert not STORE.exists()
        atomic_json(SPEC,cfg)
    assert cfg==read(SPEC)
    if args.mode in ('plan','smoke'):
        commands=tests()
        if args.mode=='smoke':
            env={k:v for k,v in os.environ.items() if not k.startswith(('SBATCH_','SLURM_','SRUN_'))}
            for cmd in (commands[0],commands[-1]):
                args=[s for s in cmd[1:] if not s.startswith(('--dependency','--kill-on-invalid'))]
                subprocess.run(['sbatch','--test-only']+args,env=env,check=True)
    elif args.mode=='gate':
        assert os.environ['SLURM_JOB_ID']
        with (ROOT/'gate.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            gate()
    else:
        assert os.environ['SLURM_JOB_ID']
        answer=read(ROOT/'decision.json')
        assert answer==control() and answer['extend']
        if args.mode=='score':
            with (ROOT/'score.lock').open('a+') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if not (ROOT/'summary.json').exists():
                    score()
                assert read(ROOT/'summary.json')['design']==digest(SPEC)
        else:
            train(args.mode,args.stage if args.mode=='stable' else int(os.environ['SLURM_ARRAY_TASK_ID']))
