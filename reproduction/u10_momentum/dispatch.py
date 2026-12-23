"""Select by calibration only, schedule bounded Slurm arrays, keep one model lineage per score."""
import os, sys, fcntl, subprocess, datetime as dt, re, shlex, shutil
from pathlib import Path
from tune import ROOT, SEARCH, read, atomic_json, config, digest, t
SRC=Path(__file__).resolve().parent
END=dt.datetime.fromisoformat('2026-12-22T12:12:00+08:00')
BASE=[9,140,61,85,40]
def now():return dt.datetime.now().astimezone()
def gate(loss):
    # Within 0.001 nats/token is worth tuning given the measured scale of reproduction noise.
    best=min(loss[k] for k in ['b70','b80','b90'])
    return best<=max(loss['b95'],loss['fixed95'])+.001
def first(loss):
    m=70 if loss['b70']<=loss['b80'] else 80
    return [[9,132,61,85,40,m],[9,140,66,85,40,m],
            [9,140,61,85,32,m],[9,140,61,96,40,m],
            [9,140,61,85,48,m],[9,146,61,85,40,m],
            [9,140,57,85,40,m],[9,140,61,73,40,m],
            [10,132,68,88,38,m],[9,140,61,85,40,60]]
def second(data):
    ranked=sorted((loss,p) for loss,p in data if p[-1] in (70,80))
    b=ranked[0][1]
    alt=150-b[-1]
    seen={tuple(p) for _,p in data}
    proposals=[]
    def add(p):
        if tuple(p) not in seen:
            seen.add(tuple(p))
            proposals.append(p)
    if b[0]==9:
        # Combine the most promising independent changes; shrink towards the anchor.
        pool=[(s,p) for s,p in ranked if p[0]==9 and p[-1]==b[-1]]
        anchor=next(s for s,p in pool if p[:-1]==BASE)
        opt=BASE+[b[-1]]
        for j in range(1,5):
            vals=[(s,p[j]) for s,p in pool if p[j]!=BASE[j]]
            if vals and min(vals)[0]<anchor:opt[j]=min(vals)[1]
        add(opt)
        add([round((u+v)/2) for u,v in zip(opt,BASE+[b[-1]])])
    add(b[:-1]+[alt])
    d,l,w,a,y,m=b
    for p in [[d,l-4,w+3,a,y,m],[d,l,w,min(100,a+7),max(25,y-5),m],
              [d,l+3,w-2,a,y,m],[d,l-5,w+3,a,y,alt],[d,l,w,a,y,65],
              [d,l,w,max(60,a-7),min(58,y+5),m],[9,135,64,90,40,alt]]:
        add(p)
    return proposals[:5]
def submit(cmd,tag):
    target=SEARCH/(tag+'.json')
    if target.exists():return read(target)['job']
    print(shlex.join(cmd))
    msg=subprocess.check_output(cmd,text=True).strip()
    print(msg)
    job=re.fullmatch(r'Submitted batch job (\d+)',msg).group(1)
    record=dict(job=job,cmd=cmd,time=now().isoformat(),root=str(ROOT),git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),files={p.name:digest(p) for p in SRC.iterdir() if p.suffix in ('.py','.sh')})
    atomic_json(target,record)
    return job
def dispatch(stage):
    from summarize import report
    report()
    if stage=='finish':return
    loss={k:read(ROOT/k/'selection.json')['calibration_nll'] for k in ('b70','b80','b90','b95')}
    loss['fixed95']=read(t.BASE/'result.json')['calibration_nll']
    allow=gate(loss)
    print('Calibration',loss,'proceed',allow)
    atomic_json(SEARCH/'gate.json',dict(calibration_nll=loss,allow=allow,tolerance=.001))
    if not allow:return
    if stage=='wave1':
        trials,start,nxt=first(loss),1,'wave2'
    else:
        assert stage=='wave2'
        data=[(loss[k],BASE+[int(k[1:])]) for k in ('b70','b80','b90')]
        for d in sorted(SEARCH.glob('trial*/config.json')):
            if int(d.parent.name[5:])>10:continue
            if (d.parent/'result.json').exists():
                data.append((read(d.parent/'selection.json')['calibration_nll'],read(d)['params']))
        if len(data)<10:
            print('Insufficient completed first-round trials')
            return
        trials,start,nxt=second(data),11,'finish'
    configs=[config(p) for p in trials]
    assert len(set(tuple(p) for p in trials))==len(trials)
    assert start+len(trials)-1<=15
    for i,c in enumerate(configs,start):
        f=SEARCH/f'trial{i:02d}'/'config.json'
        if f.exists():assert read(f)==c
        else:atomic_json(f,c)
    if (END-now()).total_seconds()<6900:
        print('No new array so close to the planned review')
        return
    assert shutil.disk_usage(ROOT).free>len(configs)*17*2**30
    end=start+len(trials)-1
    # Restrict concurrency to five single-GPU jobs; no distributed training.
    rel='reproduction/outputs/muon_q1/search'
    work='reproduction/u10_momentum'
    common=['sbatch','-p','gpu','--qos=normal','-N1','-n1','--no-requeue']
    array=common+['-c8','--mem=64G','--gres=gpu:h100:1','-t','02:25:00',f'--array={start}-{end}%5','-J','mu-'+stage,
                  '-o',rel+'/slurm-%A_%a.out','/cfs/software/slurm/session.sbatch','bash',work+'/tune.sh']
    job=submit(array,stage)
    submit(common+['-c2','--mem=6G','-t','00:15:00','-J','mu-'+nxt+'-cpu','-o',rel+'/slurm-%j.out',
                   '--dependency=afterany:'+job,work+'/dispatch.sh',nxt],stage+'-followup')
def check():
    assert gate(dict(b70=4.34,b80=4.335,b90=4.338,b95=4.336,fixed95=4.3359))
    assert not gate(dict(b70=4.34,b80=4.34,b90=4.34,b95=4.336,fixed95=4.3359))
    for k in (70,80):
        items=first({'b70':int(k!=70),'b80':int(k!=80)})
        data=[(1,BASE+[b]) for b in (70,80,90)]+[(i/10,p) for i,p in enumerate(items)]
        nxt=second(data)
        for p in items+nxt:
            c=config(p)
            assert c['flops']<=10**18 and c['flops']>.99999e18
            assert c['stages'].index('decay')+1==c['first']
        print(k,len(items),len(nxt),'distinct',len(set(tuple(p) for p in items+nxt)))
if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='check':check()
    else:
        SEARCH.mkdir(exist_ok=True,parents=True)
        with (SEARCH/'dispatch.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            dispatch(stage)
