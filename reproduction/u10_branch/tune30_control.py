"""CPU-only controller. Read actual Slurm charges before each further round."""
import argparse
import csv
import datetime
import fcntl
import math
import os
import re
import shlex
import subprocess
import time
import numpy as np
from tune30 import INITIAL, SPEC, REF, OUT, STORE, ROOT, DEST, SRC, read, atomic_json, digest, key, cell

JOURNAL=DEST/'ledger.json'
PAPER=DEST/'m2_joint'
BASE=(10,90,80,0)
FIRST={f'151232_{i}':[*v,0] for i,v in enumerate(INITIAL)}
FIRST['151242']=[10,95,75,0]
CAP=108000
GRACE=120
END={'COMPLETED','FAILED','TIMEOUT','PREEMPTED','CANCELLED','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE'}
WRAP='/cfs/software/slurm/session.sbatch'
SCRIPT='reproduction/u10_branch/tune30'
ENV={k:v for k,v in os.environ.items() if not k.startswith(('SBATCH_','SLURM_','SRUN_'))}


def accounting(jobs):
    ids=','.join(sorted({j.split('_')[0] for j in jobs}))
    raw=subprocess.check_output(['sacct','-nPX','--array','-j',ids,'-o',
        'JobID%32,State%26,ElapsedRaw,TimelimitRaw,AllocTRES%160,ExitCode'],text=True,env=ENV)
    data={}
    for line in raw.splitlines():
        j,state,elapsed,limit,tres,code=line.split('|')
        if j not in jobs:
            raise ValueError(line)
        if tres:
            assert re.search(r'(^|,)gres/gpu=1(,|$)',tres),line
        assert j not in data
        data[j]=dict(state=state.split()[0],elapsed=int(elapsed),limit=int(limit)*60,tres=tres,code=code)
    return data


def results(jobs):
    rows=[]
    for v in sorted(set(map(tuple,jobs.values()))|{BASE}):
        c=cell(*v)
        if v==BASE:
            assert digest(REF/'summary.json')==read(SPEC)['baseline']
            r=read(REF/'summary.json')['selected']['L1_joint']
        else:
            path=DEST/c['key']/'result.json'
            if not path.exists():
                continue
            obj=read(path)
            assert obj['identity']==dict(cell=c,design=digest(SPEC))
            r=obj['selected']
            assert r==min(obj['results'],key=lambda t:(t['calibration_nll'],t['k']))
            assert len(obj['results'])==len(c['arms'])
        assert math.isfinite(r['calibration_nll']) and math.isfinite(r['validation_nll'])
        row={k:c[k] for k in ('key','depth','N','lr','wd','seed','peak_lr_multiplier','peak_wd')}
        row.update({k:r[k] for k in ('k','first','last','suffix_pct','active','stable_mass','calibration_nll','validation_nll')})
        rows.append(row)
    return sorted(rows,key=lambda r:(r['seed'],r['calibration_nll'],r['key']))


def params(row):
    return row['depth'],round(row['lr']*100),round(row['wd']*100),row['seed']


def propose(rows,used):
    # Local GP surrogate on depth, LR and WD factors, with a second scale for LR*WD.
    # The shortlist is constrained to the neighborhood of the three best observed settings.
    observed=[r for r in rows if r['seed']==0]
    x=[params(r) for r in observed]
    y=np.array([r['calibration_nll'] for r in observed])
    grid=[(d,l,w,0) for d in range(8,13) for l in range(75,136,5) for w in range(50,101,5)
          if (d,l,w,0) not in used and 5300<=l*w<=9000 and
          any(abs(d-a)<=1 and abs(l-b)<=10 and abs(w-c)<=10 for a,b,c,_ in x[:3])]
    if not grid:
        return []
    def features(points):
        a,b,c,_=np.array(points,dtype=float).T
        return np.stack([a/1.6,b/17,c/17,b*c/1800],axis=1)
    def kernel(a,b):
        delta=features(a)[:,None,:]-features(b)[None,:,:]
        return np.exp(-.5*(delta**2).sum(axis=2))
    cross=kernel(grid,x)
    solve=np.linalg.solve(kernel(x,x)+.015*np.eye(len(x)),cross.T)
    mu=(np.clip(y-y.min(),0,.045)-.015)@solve+.015
    sigma=np.sqrt(np.maximum(0.,1.-(cross*solve.T).sum(axis=1)))
    utility=mu-.009*sigma
    order=[]
    for _ in range(min(8,len(grid))):
        i=int(np.argmin(utility))
        order.append(grid[i])
        utility+=.008*kernel(grid,[grid[i]])[:,0]**3
        utility[i]=np.inf
    return order


def plan(jobs,charges,rows):
    used=set(map(tuple,jobs.values()))|{BASE}
    done={params(r) for r in rows}
    free=CAP-sum(c['elapsed'] for c in charges.values())
    assert free>=0
    # 153834 was replaced before allocation by 153960 (both recorded in ledger).
    if any(c['state']=='CANCELLED' and (j!='153834' or c['elapsed']) for j,c in charges.items()):
        return []
    elected=[]
    def reserve(v,minutes):
        nonlocal free
        cost=minutes*60+GRACE
        if cost<=free and len(elected)<3:
            elected.append(dict(params=list(v),minutes=minutes))
            free-=cost
    def duration(d):
        costs=[charges[j]['elapsed'] for j,u in jobs.items() if u[0]==d and
               charges[j]['state']=='COMPLETED' and list(jobs.values()).count(u)==1]
        if costs:
            return max(100,math.ceil(max(costs)*1.19/60)+5)
        # For a resumed cell, sum all attempts, including time lost to preemption.
        totals=[sum(charges[j]['elapsed'] for j,u in jobs.items() if tuple(u)==v)
                for v in done-{BASE} if v[0]==d]
        return max(100,math.ceil(max(totals)*1.15/60)+5) if totals else 205
    for j,u in jobs.items():
        v=tuple(u)
        if v in done or list(jobs.values()).count(u)>1:
            continue
        if charges[j]['state'] not in {'TIMEOUT','NODE_FAIL','PREEMPTED','BOOT_FAIL'}:
            continue
        c=cell(*v)
        pointer=STORE/c['key']/'work/restart.json'
        if (DEST/c['key']/'complete.json').exists():
            reserve(v,35)
        elif pointer.exists():
            frac=read(pointer)['snapshots']/(c['stable_to']+len(c['anchors']))
            reserve(v,math.ceil(max(duration(v[0]),charges[j]['elapsed']/60*1.2)*(1-frac))+26)
        else:
            reserve(v,duration(v[0]))
    if elected or len(done)<6:
        return elected
    best=params(rows[0])
    extra=len(used)-len(FIRST)-1
    if extra>=1 and not any(v[-1] for v in used):
        reserve((*best[:3],1),duration(best[0]))
    for v in propose(rows,used):
        if len(elected)>=3:
            break
        reserve(v,duration(v[0]))
    return elected


def report(rows,charges,final):
    from audit import interval
    m2=read(PAPER/'score.json')
    assert m2['method']=='all_114_joint_simplex' and len(m2['weights'])==114
    for r in rows:
        r['delta_vs_m2_joint']=r['validation_nll']-m2['validation_nll']
    csvfile=DEST/'leaderboard.csv'
    with csvfile.with_suffix('.new').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    csvfile.with_suffix('.new').replace(csvfile)
    old=read(REF/'sequences.json')['best']['L1_joint']
    paper=read(PAPER/'score.json')['validation_nll']
    best=rows[0]
    diffs={}
    selected=np.array(old if params(best)==BASE else read(DEST/best['key']/'best_rows.json'))
    assert selected.shape==(4882,) and abs(selected.mean()-best['validation_nll'])<1e-8
    for name,ref,loss in [('previous',old,read(REF/'summary.json')['selected']['L1_joint']['validation_nll']),
                          ('m2_joint',read(PAPER/'rows.json'),paper)]:
        delta=selected-np.array(ref)
        assert abs(np.mean(ref)-loss)<1e-7
        diffs[name]=dict(reference_nll=loss,delta=best['validation_nll']-loss,
                         paired_text_delta_ci95={str(n):interval(delta,n) for n in (8,32)})
    spent=sum(r['elapsed'] for r in charges.values())
    summary=dict(final=final,reference=m2['method'],spent_gpu_seconds=spent,remaining_gpu_seconds=CAP-spent,accounting=charges,
                 selected=best,comparison=diffs,rows=rows)
    atomic_json(DEST/'summary.json',summary)
    print('SUMMARY',best,diffs,'spent',spent,'final',final)


def command(item=None,deps=()):
    cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','--no-requeue','-o','slurm-%j.out']
    if item:
        return cmd+['-c8','--mem=64G','--gres=gpu:h100:1','-J','u10-hp30','-t',str(item['minutes']),
                    WRAP,'bash',SCRIPT+'.sh','trial',*map(str,item['params'])]
    assert deps
    return cmd+['-c2','--mem=4G','-J','hp30-ctrl','-t','00:15:00','--dependency=afterany:'+':'.join(deps),
                WRAP,'bash',SCRIPT+'_control.sh','advance']


def submit(state,entry,cmd):
    if 'id' in entry:
        return entry['id']
    if 'pending' in entry:
        raise RuntimeError('Reconcile incomplete submission against sacct before retrying.')
    entry.update(command=cmd,pending=True,time=datetime.datetime.now().astimezone().isoformat(),
                 source={f:digest(SRC/f) for f in ('tune30_control.py','tune30_control.sh')})
    atomic_json(JOURNAL,state)
    out=subprocess.check_output(cmd,text=True,cwd=ROOT,env=ENV).strip()
    job=re.fullmatch(r'Submitted batch job (\d+)',out)[1]
    entry.update(id=job,log='slurm-'+job+'.out')
    del entry['pending']
    atomic_json(JOURNAL,state)
    with (DEST/'jobs.txt').open('a') as f:
        print(entry['time'],shlex.join(cmd),out,entry['source'],sep='\n',file=f)
    print(out)
    return job


def advance():
    here=os.environ['SLURM_JOB_ID']
    assert read(SPEC)['budget_gpu_seconds']==CAP
    state=read(JOURNAL) if JOURNAL.exists() else dict(design=digest(SPEC),jobs=FIRST.copy(),rounds={})
    assert state['design']==digest(SPEC)
    jobs=state['jobs']
    assert all(jobs[k]==v for k,v in FIRST.items())
    if here not in state['rounds']:
        if state['rounds']:
            assert list(state['rounds'].values())[-1]['next']['id']==here
        for _ in range(60):
            # The cluster's Slurm accounting daemon is reachable from the head only.
            snapshot=DEST/f'charges-{here}.json'
            if not snapshot.exists():
                time.sleep(8)
                continue
            charges=read(snapshot)
            if jobs.keys()==charges.keys() and all(c['state'] in END for c in charges.values()):
                break
            time.sleep(8)
        else:
            raise RuntimeError('Missing or active allocation in sacct')
        rows=results(jobs)
        new=plan(jobs,charges,rows)
        report(rows,charges,not new)
        state['rounds'][here]=dict(charges=charges,new=new,next={})
        atomic_json(JOURNAL,state)
    stage=state['rounds'][here]
    if not stage['new']:
        print('Search closed.')
        return
    assert sum(v['elapsed'] for v in stage['charges'].values())+sum(
        v['minutes']*60+GRACE for v in stage['new'])<=CAP
    deps=[]
    for item in stage['new']:
        jid=submit(state,item,command(item))
        jobs[jid]=item['params']
        deps.append(jid)
        atomic_json(JOURNAL,state)
    submit(state,stage['next'],command(deps=deps))


def test():
    assert len(results({}))==1
    assert set(accounting(FIRST))==set(FIRST)
    rows=results({})
    for a in FIRST.values():
        c=cell(*a)
        rows.append(dict(c,calibration_nll=4.37+.001*abs(c['depth']-10)))
    prop=propose(rows,set(map(tuple,FIRST.values()))|{BASE})
    assert len(set(prop))==8
    for elapsed in (5000,7800,9250,10000,11500,11800):
        charges={j:dict(state='COMPLETED',elapsed=elapsed) for j in FIRST}
        new=plan(FIRST,charges,rows)
        assert len(new)<=3 and elapsed*len(FIRST)+sum(t['minutes']*60+GRACE for t in new)<=CAP
        assert all(t['params'] not in FIRST.values() and tuple(t['params'])!=BASE for t in new)
        print('budget test',elapsed,len(new))
    print('OK')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['status','advance','test','freeze'])
    ap.add_argument('controller',nargs='?')
    args=ap.parse_args()
    if args.mode=='advance':
        with (DEST/'control.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            advance()
    elif args.mode=='freeze':
        assert args.controller.isdigit()
        jobs=read(JOURNAL)['jobs']
        charges=accounting(jobs)
        assert jobs.keys()==charges.keys() and all(c['state'] in END for c in charges.values())
        path=DEST/f'charges-{args.controller}.json'
        if path.exists():
            assert read(path)==charges
        else:
            atomic_json(path,charges)
        print('Frozen accounting',sum(c['elapsed'] for c in charges.values()),plan(jobs,charges,results(jobs)))
    elif args.mode=='test':
        test()
    else:
        jobs=read(JOURNAL)['jobs'] if JOURNAL.exists() else FIRST
        charges=accounting(jobs)
        assert charges.keys()==jobs.keys()
        for j,c in charges.items():
            print(j,key(*jobs[j]),c['state'],c['elapsed'])
        print('spent GPU seconds',sum(c['elapsed'] for c in charges.values()))
        for r in results(jobs):
            print(r['key'],r['k'],r['calibration_nll'],r['validation_nll'])
