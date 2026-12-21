from pathlib import Path
import datetime,fcntl,shutil,subprocess,shlex,re,sys,math
from q1_large import config
from q1_joint import OUT,ROOT,SRC,STOP,read,digest,atomic_json,verify
def submit(c,stage):
    k=c['key']
    path=OUT/'jobs.json'
    jobs=read(path) if path.exists() else {}
    for jid,j in jobs.items():
        if j['key']==k and stage!='retry':return jid
        prev=read(OUT/j['key']/'config.json')
        assert stage=='retry' or any(prev[x]!=c[x] for x in ('label','depth','lr','wd','stages')),k
    submitted={j['key'] for j in jobs.values() if j['key'].startswith(c['label']+'_')}
    limit=6 if c['label']=='double' else 12
    if len(submitted|{k})>limit:raise ValueError(f"Limit for {c['label']} is {limit}")
    assert not (OUT/k/'result.json').exists()
    if not (OUT/k/'config.json').exists():atomic_json(OUT/k/'config.json',c)
    assert read(OUT/k/'config.json')==c
    mins=math.ceil(dict(u10=123,u20=103,half=66,double=193)[c['label']]*(1-c['reuse']/c['epochs']))+(5 if c['reuse'] else 0)+(5 if c['depth']<=8 else 0)
    guard=k=='double_d10_l115_w85_a90_y35' and stage=='retry'
    if guard and Path('/cfs/homes/xcyle/project_artifacts/q1_d10_restart/marker.json').exists():mins=105
    cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c8','--mem=64G','--gres=gpu:h100:1',
         '-t',str(mins),'--deadline=2026-12-20T11:21:00','--no-requeue','-J','q1_'+k,'-o','slurm-%j.out',
         '/cfs/software/slurm/session.sbatch','bash',('reproduction/u10_branch/q1_large.sh' if c['depth']>12 else 'reproduction/u10_branch/q1_guard.sh' if guard else 'reproduction/u10_branch/q1_extra.sh' if c['label']=='double' else 'reproduction/u10_branch/q1_joint.sh'),k]
    now=datetime.datetime.now().astimezone().isoformat()
    rec=dict(key=k,command=cmd,time=now,stage=stage,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        files={s:digest(SRC/s) for s in ('q1_large.py','q1_large.sh','q1_guard.py','q1_guard.sh','q1_extra.py','q1_extra.sh','q1_joint.py','q1_joint.sh','q1_submit.py','power_third.py','period2h.py','frequency.py')},
        environment='llmenv + .venv, BF16 H100 SDPA torch.compile')
    msg=subprocess.check_output(cmd,cwd=ROOT,text=True).strip()
    jid=re.fullmatch(r'Submitted batch job (\d+)',msg).group(1)
    rec['log']=str(ROOT/f'slurm-{jid}.out')
    jobs[jid]=rec
    atomic_json(path,jobs)
    with (OUT/'jobs.txt').open('a') as f:
        print(now,rec['git'],rec['files'],rec['environment'],shlex.join(cmd),msg,rec['log'],sep='\n',file=f)
    print(msg,k,mins,flush=True)
    return jid

if __name__=='__main__':
    assert (ROOT/'.venv/bin/python').is_file() and shutil.which('sbatch')
    cases=[]
    for line in sys.stdin:
        if line.strip() and not line.startswith('#'):
            label,*params=line.split()
            c=config(label,*map(int,params));verify(c)
            cases.append(c)
    with (OUT/'submit.lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        for c in cases:submit(c,sys.argv[1])
