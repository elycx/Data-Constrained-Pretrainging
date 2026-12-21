"""Record the exact resource request for each independent single-GPU trial."""
import os,sys,subprocess,time,datetime,shlex,fcntl,re
from pathlib import Path
from frequency import OUT,config,read,atomic_json,digest,ROOT,SHA
SRC=Path(__file__).resolve().parent
JOBS=OUT/'jobs.json'
def submit(v,reason,retry=False):
    y,d,l,w,seed=v
    c=config(*v)
    assert read(OUT/'design_y34.json')['code']==SHA
    assert not (OUT/c['key']/'result.json').exists()
    dur={8:131,9:119,10:111,11:107}[d]
    with (OUT/'submit.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs=read(JOBS) if JOBS.exists() else {}
        if not retry:assert all(r['v']!=list(v) for r in jobs.values())
        name='fr'+str(y)+'d'+str(d)+'l'+str(l)+'w'+str(w)
        cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c8','--mem=64G','--gres=gpu:h100:1',
             '-t',str(dur),'--no-requeue','-J',name,'-o','slurm-%j.out',
             '/cfs/software/slurm/session.sbatch','bash','reproduction/u10_branch/frequency.sh','trial',*map(str,v)]
        r=dict(v=list(v),key=c['key'],reason=reason,command=cmd,submitted=time.time(),
            git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            sources={s:digest(SRC/s) for s in ('frequency.py','frequency.sh','frequency_submit.py','period2h.py')},
            env='llmenv + .venv, H100, SDPA, torch.compile, BF16')
        msg=subprocess.check_output(cmd,cwd=ROOT,text=True).strip()
        print(msg,c['key'],reason,flush=True)
        jid=re.fullmatch(r'Submitted batch job (\d+)',msg).group(1)
        r['log']=str(ROOT/f'slurm-{jid}.out')
        jobs[jid]=r
        atomic_json(JOBS,jobs)
        with (OUT/'jobs.txt').open('a') as f:
            print(datetime.datetime.now().isoformat(),r['env'],r['git'],r['sources'],reason,shlex.join(cmd),msg,r['log'],sep='\n',file=f)
        return jid
if __name__=='__main__':
    if sys.argv[1]=='y34':
        for y in (3,4):
            submit((y,9,140,60,0),'matched D9 extension, LR 1.40 and WD 0.60')
    else:submit(tuple(map(int,sys.argv[2:7])),sys.argv[7],retry=sys.argv[1]=='retry')
