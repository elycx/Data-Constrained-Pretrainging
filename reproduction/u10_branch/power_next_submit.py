import fcntl,subprocess,shlex,datetime,re,sys,shutil
from power_next import SHARED, first, OUT, ROOT, SRC, GRID, key, config, digest, read, atomic_json, plan
def submit(k,mins,dependency=None):
    path=OUT/'jobs.json'
    jobs=read(path) if path.exists() else {}
    matches=[jid for jid,j in jobs.items() if j['key']==k]
    if matches:return matches[-1]
    assert not (OUT/k/'result.json').exists()
    cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c8','--mem=64G','--gres=gpu:h100:1',
         '-t',str(mins),'--no-requeue','-J','pw2_'+k,'-o','slurm-%j.out']
    if dependency:cmd+=['--dependency=afterok:'+dependency,'--kill-on-invalid-dep=yes']
    cmd+=['/cfs/software/slurm/session.sbatch','bash','reproduction/u10_branch/power_next.sh',k]
    now=datetime.datetime.now().astimezone().isoformat()
    rec=dict(key=k,command=cmd,time=now,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        files={s:digest(SRC/s) for s in ('power_grid.py','power_next.sh','power_next.py','power_next_submit.py','period2h.py','frequency.py')},
        environment='llmenv + .venv, BF16 H100 SDPA torch.compile')
    msg=subprocess.check_output(cmd,cwd=ROOT,text=True).strip()
    jid=re.fullmatch(r'Submitted batch job (\d+)',msg).group(1)
    rec['log']=str(ROOT/f'slurm-{jid}.out')
    jobs[jid]=rec
    atomic_json(path,jobs)
    with (OUT/'jobs.txt').open('a') as f:
        print(now,rec['git'],rec['files'],rec['environment'],shlex.join(cmd),msg,rec['log'],sep='\n',file=f)
    print(msg,k,flush=True)
    return jid
if __name__=='__main__':
    plan()
    assert (ROOT/'.venv/bin/python').is_file() and shutil.which('sbatch')
    assert (OUT/'p75/ready.json').exists() or shutil.disk_usage(OUT).free>4*2**30
    with (OUT/'submit.lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        j=submit('prefix',20)
        for v in GRID:
            name=key(*v)
            if name!=SHARED:submit(name,96 if v[0]==2 else 86,j if v[0]==3 else None)
