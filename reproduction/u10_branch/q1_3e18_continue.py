import datetime,fcntl,shlex,subprocess,re,sys
from q1_3e18 import OUT,ROOT,SRC,read,config,verify,atomic_json,digest
def submit(name,args,mins,dep,cpu=False):
    cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1']
    cmd+=(['-c2','--mem=4G'] if cpu else ['-c8','--mem=64G','--gres=gpu:h100:1'])
    cmd+=['--no-requeue','-t',str(mins),'--dependency='+dep,'--kill-on-invalid-dep=yes','-J',name,'-o','slurm-%j.out','/cfs/software/slurm/session.sbatch','bash',*args]
    rec=dict(key='larger',command=cmd,time=datetime.datetime.now().astimezone().isoformat(),
            git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            files={p.name:digest(p) for p in SRC.glob('q1_3e18*') if p.is_file()},
            environment='llmenv + .venv '+('CPU' if cpu else 'H100 BF16 SDPA torch.compile'))
    msg=subprocess.check_output(cmd,cwd=ROOT,text=True).strip()
    jid=re.fullmatch(r'Submitted batch job (\d+)',msg).group(1)
    rec['log']=str(ROOT/f'slurm-{jid}.out')
    with (OUT/'jobs.txt').open('a') as f:print(rec['time'],rec['git'],rec['files'],rec['environment'],shlex.join(cmd),msg,rec['log'],sep='\n',file=f)
    print(msg,name,flush=True)
    return jid,rec
if __name__=='__main__':
    with (OUT/'submit.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=OUT/'jobs.json';jobs=read(path)
        c=config('larger');verify(c);assert c==read(OUT/'larger/config.json')
        assert not (OUT/'larger/result.json').exists()
        assert [j for j in jobs if jobs[j]['key']=='larger'][-1]=='164373'
        wd='165430';assert jobs[wd]['key']=='wd'
        script='reproduction/u10_branch/q1_3e18_split.sh'
        first,r=submit('q3_d13a',[script,'first'],145,'after:'+wd+'+10')
        jobs[first]=r;atomic_json(path,jobs)
        last,r=submit('q3_d13b',[script,'last'],148,'afterok:'+first)
        jobs[last]=dict(**r,prior_part=first);atomic_json(path,jobs)
        rep,r=submit('q3-report',['reproduction/u10_branch/q1_3e18_report.sh','final'],6,'afterok:'+wd+':'+last,True)
        atomic_json(OUT/'report_job.json',{rep:dict(r,key='report')})
