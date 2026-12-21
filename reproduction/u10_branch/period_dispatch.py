"""Short CPU Slurm decisions triggered by light accounting checks on the head."""
import csv,datetime,fcntl,math,os,subprocess,re,shlex,sys,time
from pathlib import Path
from period15 import make,INITIAL_V,DEST,BULK,SCRATCH,DEADLINE,STOP,EXT,read,digest,atomic_json,basepath,SRC
from period2h import ROOT
LEDGER=DEST/'ledger.json'
STATUS=DEST/'accounting.json'
SCHEDULE=DEST/'scheduler.json'
FIRST={f"{154954 if i<5 else 154955}_{i}":dict(v=list(v),name=make(v)['key'],reason='initial')
       for i,v in enumerate(INITIAL_V)}
END={'COMPLETED','PREEMPTED','FAILED','TIMEOUT','CANCELLED','NODE_FAIL','OUT_OF_MEMORY','BOOT_FAIL','DEADLINE'}
ENV={k:v for k,v in os.environ.items() if not k.startswith(('SLURM_','SBATCH_','SRUN_'))}
WRAP='/cfs/software/slurm/session.sbatch'
SCRIPT='reproduction/u10_branch/'
LIMIT=7
LENGTH={d:read(basepath(d))['whole'] for d in range(8,13)}
M2=read(DEST.parent/'u10_branch/tune30/m2_joint/score.json')['validation_nll']

def params(c):
    return c['depth'],round(c['lr']*100),round(c['wd']*100),c['start'],c['n'],c['m'],c['seed']

def ledger():
    return read(LEDGER) if LEDGER.exists() else dict(jobs=FIRST.copy(),history=[])

def account(jobs):
    ids=','.join(sorted({j.split('_')[0] for j in jobs}))
    text=subprocess.check_output(['sacct','--array','-nPX','-j',ids,'-o','JobID%32,State%32,ElapsedRaw,AllocTRES%160,ExitCode,Start,End'],env=ENV,text=True)
    a={}
    for line in text.splitlines():
        j,state,elapsed,resources,code,start,end=line.split('|')
        if j not in jobs:continue
        assert j not in a
        a[j]=dict(state=state.split()[0],seconds=int(elapsed),resources=resources,code=code,start=start,end=end)
    if jobs.keys()!=a.keys():raise ValueError('Delayed sacct records')
    return a

def rows(jobs):
    out=[]
    for v in sorted({tuple(j['v']) for j in jobs.values()}):
        c=make(v)
        file=DEST/c['key']/'result.json'
        if not file.exists():continue
        r=read(file)
        assert r['config']==c and r['gap']<=1e-7 and r['finished']<=DEADLINE
        assert r['job'] and abs(sum(r['weights'])-1)<1e-9 and len(r['weights'])==LENGTH[v[0]]
        row={k:c[k] for k in ('key','depth','N','lr','wd','start','prefix_epochs','n','m','seed','flops','epochs','peak_lr','peak_wd')}
        row.update(calibration_nll=r['calibration_nll'],validation_nll=r['validation_nll'],active=sum(r['active'].values()),
                   decay_mass=r['mass']['decay'],prefix_mass=r['mass']['prefix'],delta_m2=r['validation_nll']-M2)
        assert all(math.isfinite(row[k]) for k in ('calibration_nll','validation_nll'))
        out.append(row)
    return sorted(out,key=lambda r:(r['seed'],r['calibration_nll'],r['key']))

def table(record,charges,done):
    if done:
        new=DEST/'leaderboard.tmp'
        with new.open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(done[0]))
            w.writeheader()
            w.writerows(done)
        new.replace(DEST/'leaderboard.csv')
    atomic_json(DEST/'summary.json',dict(time=time.time(),deadline=DEADLINE,completed=len(done),m2_joint=M2,
        gpu_seconds=sum(x['seconds'] for x in charges.values()),best=done[0] if done else None,rows=done))

def grid(d,l,w,frac,n,m,seed=0):
    return d,l,w,round(frac*LENGTH[d]),n,m,seed

def suggest(done,used):
    # Complete interpretable contrasts before fitting the local surrogate.
    pilot=[grid(9,100,70,.25,1,1),grid(9,105,70,.25,2,2),grid(10,100,70,.25,2,2),grid(8,100,70,.25,2,2),
           grid(9,100,70,.25,2,1),grid(9,100,70,.25,1,2),grid(9,100,70,.125,2,2),
           grid(9,110,70,.25,2,2),grid(9,100,80,.25,2,2),grid(9,100,60,.25,2,2),
           grid(11,100,70,.25,2,2),grid(9,100,70,.25,4,4),grid(9,100,70,.375,4,2)]
    search=[r for r in done if not r['seed']]
    left=(STOP-time.time())/3600
    options=[]
    if len(search)>=6:
        best=params(search[0])
        if best==grid(9,140,60,.5,2,2) and params(search[1])==grid(9,130,65,.5,2,3):
            options.append((grid(9,140,60,.5,2,3),'cross leading peaks with runner-up period at the same start'))
        # Allocate repeat seeds late enough to test mature configurations.
        if len(search)>=14 or left<5:
            options.append(((*best[:6],1),'repeat current calibration winner'))
        if left<5.5 or len(search)>=26:
            options.extend([((*best[:6],2),'third seed of calibration winner'),
                            ((*params(search[1])[:6],1),'repeat current runner-up')])
        if left<3.8:
            options.append(((*params(search[1])[:6],2),'third seed of runner-up'))
    options.extend((v,'controlled comparison') for v in pilot[:4])
    if len(search)>=6:
        # Compare duty cycles when halving n helps at fixed m. Preserve a like-for-like
        # comparison on D9 and probe a higher peak on the best pattern.
        losses={params(r):r['calibration_nll'] for r in search}
        a=grid(9,100,70,.25,2,2)
        b=grid(9,100,70,.25,4,2)
        if a in losses and b in losses and losses[a]<losses[b]:
            options.append((grid(9,100,70,.25,1,2),'reduce consecutive decays at fixed stable length'))
        mid=grid(9,100,70,.50,2,2)
        if mid in losses and a in losses and losses[mid]<losses[a]:
            options.extend([(grid(9,100,70,.70,2,2),'extend stable prefix with identical peaks and period'),
                            (grid(9,105,70,.50,2,2),'higher LR at the improved midpoint'),
                            (grid(9,110,70,.65,2,2),'late start and higher peak')])
        one_two=grid(9,100,70,.25,1,2)
        if one_two in losses and a in losses and losses[one_two]<losses[a]:
            pivot=min((r for r in search if r['depth']==9 and r['n']==r['m']==2),
                      key=lambda r:r['calibration_nll'])
            d,l,w,p,n,m,_=params(pivot)
            options.extend([((9,105,70,56,1,2,0),'transfer 1+2 to LR 1.05'),
                            ((9,105,80,56,2,2,0),'WD contrast at LR 1.05'),
                            ((9,105,60,56,2,2,0),'lower WD at LR 1.05'),
                            ((9,l,w,p,1,2,0),'test 1+2 on best D9 2+2 setting')])
            if len(search)>=19 and len(used)%5==0:
                options.append(((9,l,w,p,2,3,0),'extend stable portion at best D9 peak'))
        # Crossing LR and prefix at fixed WD tests the two strongest regions separately.
        late=grid(9,110,70,.65,2,2)
        early=grid(9,120,70,.25,2,2)
        if late in losses and early in losses and max(losses[late],losses[early])<losses[a]:
            options.extend([(grid(9,120,70,.65,2,2),'match high LR at the better late start'),
                            (grid(9,130,65,.50,2,2),'raise LR and partially offset its WD product'),
                            (grid(9,120,70,.50,2,2),'high LR midpoint vs early and late schedules'),
                            (grid(9,110,70,.65,1,1),'shorter period at fixed late-start duty ratio')])
        late_high=grid(9,120,70,.65,2,2)
        if late in losses and late_high in losses and max(losses[late],losses[late_high])<=min(losses.values())+.002:
            options.extend([(grid(9,115,70,.65,2,2),'interpolate two leading LR values'),
                            (grid(9,120,65,.65,2,2),'WD contrast with late start and LR 1.20'),
                            (grid(9,115,70,.75,2,2),'later start around interpolated peak')])
        high=grid(9,130,65,.5,2,2)
        if best==grid(9,130,65,.5,2,3):
            options.extend([(grid(9,115,70,.65,2,2),'interpolate between LR 1.10 and 1.20 at WD 0.70'),
                            (grid(9,130,65,.65,2,3),'later start with leading 2+3 pattern'),
                            (grid(9,140,60,.50,2,3),'transfer 2+3 to higher LR at similar LR times WD')])
        if high in losses and losses[high]<=min(losses.values())+.003:
            options.extend([(grid(9,140,60,.5,2,2),'raise LR again with similar LR times WD'),
                            (grid(9,115,70,.65,2,2),'interpolate 1.10 and 1.20 at fixed WD'),
                            (grid(9,130,65,.65,2,2),'check later start at the new leading peak'),
                            (grid(9,130,70,.5,2,2),'WD contrast at LR 1.30'),
                            (grid(10,130,65,.5,2,2),'matching peak and start in D10'),
                            (grid(9,130,65,.5,2,3),'longer stable period at LR 1.30')])
        if len(search)>=7:
            d,l,w,start,n,m,_=best
            options.append((grid(9,120,70,.25,2,2),'higher LR at matching D9 schedule'))
            if len(search)>=9 and len(used)%3==0:
                for frac in (.50,.65,.125):
                    v=grid(d,l,w,frac,n,m)
                    if v not in used:
                        options.append((v,'vary just the start of the current best cycle'))
                        break
            if len(search)>=10 and len(used)%4==1:
                for dl,dw in [(10,0),(0,10),(0,-10),(-5,0)]:
                    v=(d,l+dl,w+dw,start,n,m,0)
                    if 75<=v[1]<=135 and 45<=v[2]<=105 and v not in used:
                        options.append((v,'one-factor peak contrast around calibration leader'))
                        break
    if len(search)<5:
        options.extend((v,'coverage') for v in pilot[4:])
        return [(v,why) for v,why in options if v not in used]
    import numpy as np
    observed=[params(r) for r in search]
    y=np.array([r['calibration_nll'] for r in search])
    top=observed[:4]
    pool=set()
    patterns=[(1,1),(2,1),(1,2),(2,2),(3,1),(3,2),(2,3),(3,3),(4,1),(4,2),(4,3),(4,4),(6,1),(6,2),(6,3),(8,2),(2,4),(1,3)]
    for d,l,w,start,n,m,_ in top:
        for a,b in patterns:pool.add((d,l,w,start,a,b,0))
        for frac in (.08,.125,.20,.25,.30,.375,.45,.50,.60,.70,.75):
            pool.add(grid(d,l,w,frac,n,m))
        for h in range(max(8,d-1),min(12,d+1)+1):
            for dl in (-10,-5,0,5,10):
                for dw in (-10,-5,0,5,10):
                    if 75<=l+dl<=135 and 45<=w+dw<=105 and 4600<=(w+dw)*(l+dl)<=10000:
                        pool.add(grid(h,l+dl,w+dw,start/LENGTH[d],n,m))
    pool.update(pilot)
    pool=sorted(pool-used)
    def feat(points):
        d,l,w,p,n,m,_=np.array(points,float).T
        return np.stack([d/1.35,l/19,w/20,l*w/2200,p/np.array([LENGTH[int(i)] for i in d])/.32,
                        np.log(n)/1.3,np.log(m)/1.35,(n/(n+m))/.32],axis=1)
    def kernel(a,b):
        dif=feat(a)[:,None,:]-feat(b)[None,:,:]
        return np.exp(-.5*(dif**2).sum(2))
    cross=kernel(pool,observed)
    inv=np.linalg.solve(kernel(observed,observed)+.05*np.eye(len(y)),cross.T)
    scale=max(.009,min(.022,np.std(y)*1.6))
    mean=(np.clip(y-y.min(),0,.060)-scale)@inv+scale
    sd=np.sqrt(np.maximum(0,1-(cross*inv.T).sum(1)))
    utility=mean-(.78 if left>4.5 else .28)*scale*sd
    active=[v for v in used if v not in observed and v[6]==0]
    if active:utility+=.007*(kernel(pool,active)**4).sum(1)
    for rank in range(min(len(pool),30)):
        i=int(np.argmin(utility))
        v=pool[i]
        options.append((v,'local GP on calibration NLL'))
        utility+=.008*kernel(pool,[v])[:,0]**4
        utility[i]=np.inf
        if rank in (0,2,4):
            options.extend((a,'controlled comparison') for a in [next((u for u in pilot[4:] if u not in used and u not in [b[0] for b in options]),None)] if a)
    return [(v,why) for v,why in options if v not in used]

def costs(v):
    c=make(v)
    initial=v in INITIAL_V
    t=(BULK if initial else SCRATCH)/c['key']
    ptr=t/'work/restart.json'
    start=read(ptr)['update'] if ptr.exists() else c['reuse']
    left=max(0,c['epochs']-start)
    # Based on observed seconds per training epoch including both evaluations.
    duration=math.ceil((left*{8:24,9:26,10:34,11:40,12:48}[v[0]]*1.13+480)/60)
    if (DEST/c['key']/'complete.json').exists():duration=15
    nbytes=sum(f.stat().st_size for f in t.glob('*.f32.zst'))
    already=sum(f.stat().st_size for f in (t/'work').glob('restart_*.pt'))
    pack=max(0,(c['epochs']-c['reuse'])*41_000_000-nbytes)
    ckpt=max(0,round(c['N']*52)-already)
    if not initial and t.is_symlink():
        assert t.resolve()==(DEST/'scratch_oss'/c['key']).resolve()
        return duration,0,pack+ckpt
    return duration,pack+(ckpt if initial else 0),0 if initial else ckpt

def free():
    path='/cfs/homes/xcyle'
    cfs=int(os.getxattr(path,'ceph.quota.max_bytes'))-int(os.getxattr(path,'ceph.dir.rbytes'))
    stat=os.statvfs(DEST)
    return cfs-5_000_000_000,stat.f_bavail*stat.f_frsize-6_000_000_000

def dispatch(cmd):
    out=subprocess.check_output(cmd,env=ENV,cwd=ROOT,text=True).strip()
    jid=re.fullmatch(r'Submitted batch job (\d+)',out)[1]
    with (DEST/'jobs.txt').open('a') as f:
        print(datetime.datetime.now().astimezone().isoformat(),shlex.join(cmd),out,sep='\n',file=f)
    print(out,flush=True)
    return jid

def schedule(record,charges,done,simulate=False):
    jobs=record['jobs']
    assert jobs.keys()==charges.keys()
    used={tuple(j['v']) for j in jobs.values()}
    success={params(r) for r in done}
    active={tuple(jobs[j]['v']) for j,s in charges.items() if s['state'] not in END}
    options=[]
    for v in sorted(used-success-active):
        attempts=[charges[j] for j,meta in jobs.items() if tuple(meta['v'])==v]
        if len(attempts)<4 and attempts[-1]['state'] in ('PREEMPTED','TIMEOUT','NODE_FAIL','BOOT_FAIL'):
            options.append((v,'restart from last completed checkpoint'))
    options.extend(suggest(done,used))
    # Use the exact stored D10 boundary only where the entire training prefix agrees.
    if (STOP-time.time())<6000:
        for r in [135,90]:
            for n,m in [(2,3),(2,2),(1,2)]:
                v=(10,90,80,r,n,m,0)
                if v not in used:options.append((v,'short follow-up using exact stable prefix'))
    a,b=free()
    for v in active:
        _,x,y=costs(v)
        a-=x;b-=y
    add=[]
    # Avoid starting new comparisons that cannot finish before the cutoff.
    for v,reason in options:
        if len(active)>=LIMIT:break
        if v in active:continue
        dur,x,y=costs(v)
        if dur*60+240>STOP-time.time():continue
        c=make(v)
        if x>a and v not in INITIAL_V and x+y<=b and not (SCRATCH/c['key']).exists():
            if not simulate:
                work=DEST/'scratch_oss'/c['key']
                work.mkdir(parents=True,exist_ok=True)
                (SCRATCH/c['key']).symlink_to(work,target_is_directory=True)
            x,y=0,x+y
        if x>a or y>b:continue
        if (DEST/c['key']/'result.json').exists():continue
        cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c8','--mem=64G','--gres=gpu:h100:1',
             '--no-requeue','-t',str(dur),'--deadline=2026-12-18T12:36:00','-J','period15','-o','slurm-%j.out',
             WRAP,'bash',SCRIPT+'period15.sh','trial',*map(str,v)]
        meta=dict(v=list(v),name=c['key'],reason=reason,minutes=dur,command=cmd,
                  decided=time.time(),n_results=len(done),leading=done[0]['key'] if done else None)
        print('DECISION',c['key'],reason,'minutes',dur,flush=True)
        if not simulate:
            assert os.environ['SLURM_JOB_ID'] and not (DEST/'pause').exists()
            record['submitting']=meta
            atomic_json(LEDGER,record)
            jid=dispatch(cmd)
            jobs[jid]=meta
            del record['submitting']
            atomic_json(LEDGER,record)
        add.append(meta)
        a-=x;b-=y;active.add(v)
    return add

def advance():
    with (DEST/'schedule.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rec=ledger()
        assert 'submitting' not in rec
        charges=read(STATUS)
        if charges.keys()!=rec['jobs'].keys():return
        done=rows(rec['jobs'])
        table(rec,charges,done)
        if (DEST/'pause').exists():return
        rec['history'].append(dict(controller=os.environ['SLURM_JOB_ID'],at=time.time(),
            scores=[[r['key'],r['calibration_nll']] for r in done if not r['seed']]))
        atomic_json(LEDGER,rec)
        schedule(rec,charges,done)

def watch():
    # Only lightweight Slurm queries and submission of short CPU jobs on the login node.
    with (DEST/'watch.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read(SCHEDULE) if SCHEDULE.exists() else dict(cpu=[],terminal=[],last=0)
        while time.time()<DEADLINE:
            try:
                rec=ledger()
                if 'submitting' in rec:
                    time.sleep(20)
                    continue
                jobs=rec['jobs']
                charges=account(jobs)
                terminal=sorted(j for j,r in charges.items() if r['state'] in END)
                live=len(charges)-len(terminal)
                pending=state['cpu'][-1:] or []
                busy=bool(pending) and account({pending[0]:None})[pending[0]]['state'] not in END
                if not busy:
                    atomic_json(STATUS,charges)
                now=time.time()
                if now>=STOP+10:
                    for j,r in charges.items():
                        if r['state'] not in END:
                            subprocess.run(['scancel',j],check=False)
                    if not live:break
                elif not busy and not (DEST/'pause').exists():
                    changed=terminal!=state['terminal']
                    if changed or (now-state['last']>=1200 and live<LIMIT and now<STOP-1800):
                        cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c2','--mem=4G','-t','00:05:00','--no-requeue',
                             '--deadline=2026-12-18T12:40:00','-J','per-plan','-o','slurm-%j.out',WRAP,'bash',SCRIPT+'period_dispatch.sh','advance']
                        if now<STOP-420:
                            jid=dispatch(cmd)
                            state['cpu'].append(jid)
                            state.update(terminal=terminal,last=now)
                            atomic_json(SCHEDULE,state)
                    if now>STOP-1750 and not live:break
            except (subprocess.CalledProcessError,ValueError,FileNotFoundError,KeyError) as exc:
                print(datetime.datetime.now(),'watch',exc,flush=True)
            time.sleep(95 if time.time()<STOP-240 else 30)
        print('Controller finished.',flush=True)

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='watch':watch()
    elif mode=='advance':advance()
    elif mode=='status':
        rec=ledger()
        charges=account(rec['jobs'])
        done=rows(rec['jobs'])
        print('GPU-sec',sum(s['seconds'] for s in charges.values()),'results',len(done),'launches',len(charges))
        for r in done[:6]:print(r['key'],r['calibration_nll'],r['validation_nll'])
        for j,s in charges.items():
            if s['state'] not in END:print(j,rec['jobs'][j]['name'],s['state'],s['seconds'])
    elif mode=='test':
        rec=ledger()
        charges=account(rec['jobs'])
        assert len(charges)==len(rec['jobs'])
        print(free())
        print('remaining seconds',STOP-time.time())
        assert all(make(v)['key']==m['name'] for m in rec['jobs'].values() for v in [tuple(m['v'])])
        mock=[dict(make(v),calibration_nll=4.35+i/1000) for i,v in enumerate(INITIAL_V)]
        options=suggest(mock,set(INITIAL_V))
        assert len(options)>=10 and not any(v in INITIAL_V for v,r in options)
        for v,r in options:make(v)
        print('simulation',options[:5])
        dd={j:dict(s,state='COMPLETED') for j,s in charges.items()}
        schedule(rec,dd,mock,simulate=True)
    else:raise ValueError(mode)
