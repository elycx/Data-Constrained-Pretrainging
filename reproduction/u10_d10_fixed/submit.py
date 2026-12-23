import subprocess,sys,os,shlex,fcntl,shutil,datetime,re
from fixed import OUT,ARCHIVE,config,read,q,atomic_json,digest,Path
SRC=Path(__file__).resolve().parent
INITIAL=[[140,60,80,30],[131,68,85,36],[124,68,85,36],[138,68,85,36],
         [131,61,85,36],[131,75,85,36],[136,64,95,28],[126,73,76,44]]
def submit(stage,items):
    assert stage in (1,2,3) and len(items)==(8 if stage==1 else 4)
    start={1:1,2:9,3:13}[stage]
    stop=start+len(items)-1
    dest=OUT/f'wave{stage}.json'
    assert not dest.exists()
    prev=[]
    for i in range(1,start):
        d=OUT/f'trial{i:02d}'
        assert (d/'result.json').is_file()
        prev.append(read(d/'config.json')['params'])
    assert len(set(map(tuple,prev+items)))==stop
    assert shutil.disk_usage(OUT).free>len(items)*15*2**30
    cfg=[config(p) for p in items]
    for s,h in cfg[0]['data'].items():assert digest(q.data(10**7)/f'{s}.bin')==h['sha256']
    for i,c in enumerate(cfg,start):
        d=OUT/f'trial{i:02d}'
        assert not (d/'result.json').exists()
        if (d/'config.json').exists():assert read(d/'config.json')==c
        else:atomic_json(d/'config.json',c)
        print(i,c['params'],'first',c['first'],'decays',c['decays'],'peak',c['peak_lr'],c['peak_wd'])
    cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c8','--mem=64G','--gres=gpu:h100:1','--no-requeue','-t','02:25:00',
         '-J',f'd10fix{stage}',f'--array={start}-{stop}%4','-o',str(OUT/'slurm-%A_%a.out'),
         '/cfs/software/slurm/session.sbatch','bash',str(SRC/'run.sh')]
    print(shlex.join(cmd))
    stamp=datetime.datetime.now().astimezone().isoformat()
    info=dict(stage=stage,params=items,command=cmd,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              upstream=subprocess.check_output(['git','-C','upstream','rev-parse','HEAD'],text=True).strip(),
              hashes={p.name:digest(p) for p in [*SRC.glob('*.py'),SRC/'run.sh',Path('.momentum/env.sh')]},time=stamp,
              environment='llmenv + .momentum/pkgs, H100, torch.compile SDPA bf16')
    msg=subprocess.check_output(cmd,text=True).strip()
    print(msg)
    job=re.fullmatch(r'Submitted batch job (\d+)',msg).group(1)
    atomic_json(dest,dict(info,job=job))
    with (OUT/'jobs.txt').open('a') as f:print(stamp,shlex.join(cmd),msg,sep='\n',file=f)
if __name__=='__main__':
    stage=int(sys.argv[1])
    with (OUT/'submit.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        submit(stage,INITIAL if stage==1 else read(OUT/f'plan{stage}.json')['items'])
