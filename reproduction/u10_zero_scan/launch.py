"""Submit position-only D9 trials in recorded waves, never overwrite a finished run."""
import subprocess,sys,os,shlex,fcntl,shutil,datetime,re,json
from scan import OUT,SRC,REF,source,config,step,read,digest,path,atomic_json
def case(n,events,par=0,h=161,save=(),purpose='search'):
    return dict(trial=n,events=[list(x) if isinstance(x,(list,tuple)) else [x,1] for x in events],
                source=[par,h],save=list(save),purpose=purpose)
def batch(stage):
    if stage==1:
        return [
         case(1,[162],0,97,[113,121,131,139,145,154,160],'reference replay from 97'),
         case(2,[162],0,161,[174,180,188,193,201],'reference replay from 161'),
         case(3,[177],save=[197]),case(4,[162,194],2,193),case(5,[(162,11)]),
         case(6,[(162,21)]),case(7,[163]),case(8,[162,202],2,201)]
    if stage==2:
        return [case(9,[162,177],2,174),case(10,[162,188],2,180),case(11,[177,202]),case(12,[(162,11),194])]
    if stage==3:
        return [case(13,[114],1,113),case(14,[132],1,131,[173]),
                case(15,[146],1,145,[180]),case(16,[155],1,154),
                case(17,[114,162],1,113),case(18,[132,177],1,131),
                case(19,[146,188],1,145),case(20,[162,181],2,180),
                case(21,[194]),case(22,[205])]
    return read(OUT/f'plan{stage}.json')['items']
def main(stage,do,parallel):
    items=batch(stage)
    jobfile=OUT/f'wave{stage}.json'
    assert not jobfile.exists()
    first,last=items[0]['trial'],items[-1]['trial']
    assert [x['trial'] for x in items]==list(range(first,last+1))
    assert 1<=parallel<=4
    prev=[]
    for i in range(1,first):
        p=read(path(i)/'spec.json')
        prev.append(p['events'])
    estimate=0
    for it in items:
        c=config(it)
        if it['purpose']=='search':assert it['events'] not in prev
        prev.append(it['events'])
        src=source(it)
        h=c['shared']
        ptr=read(src/'work/restart.json')
        assert ptr['update']==h and ptr['row']==1211+h*4883
        assert (src/'work'/f"restart_{ptr['slot']}.pt").stat().st_size>10**9
        estimate+=(226-h)*42000000+(len(it['save'])+2)*1750000000
        print(it['trial'],it['events'],c['zero_steps'],it['source'],[c['stages'][e-1] for e,k in it['events']])
    free=shutil.disk_usage(OUT).free
    print('projected GB, free GB',round(estimate/1e9,2),round(free/1e9,2))
    assert free>estimate+26*2**30
    if not do:return
    assert (OUT.parent/'serial95/zero2377/result.json').is_file()
    for it in items:
        d=path(it['trial'])
        d.mkdir(exist_ok=True)
        assert not (d/'complete.json').exists()
        for key,data in [('spec',it),('config',config(it))]:
            f=d/(key+'.json')
            if f.exists():assert read(f)==data
            else:atomic_json(f,data)
    limit='01:55:00' if min(it['source'][1] for it in items)<145 else '01:02:00'
    cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c8','--mem=64G','--gres=gpu:h100:1','--no-requeue',
         '-o',str(OUT/'slurm-%A_%a.out'),'-t',limit,'-J',f'zero-s{stage}',f'--array={first}-{last}%{parallel}',
         '/cfs/software/slurm/session.sbatch','bash',str(SRC/'run.sh')]
    info=dict(stage=stage,items=items,command=cmd,git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              upstream=subprocess.check_output(['git','-C','upstream','rev-parse','HEAD'],text=True).strip(),
              hashes={p.name:digest(p) for p in [*SRC.glob('*.py'),SRC/'run.sh',SRC.parent/'u10_momentum/reset70_controls.py',__import__('pathlib').Path('.momentum/env.sh')]},
              time=datetime.datetime.now().astimezone().isoformat(),environment='llmenv + .momentum/pkgs, H100, torch.compile SDPA bf16')
    print(shlex.join(cmd))
    msg=subprocess.check_output(cmd,text=True).strip()
    print(msg)
    job=re.fullmatch(r'Submitted batch job (\d+)',msg).group(1)
    atomic_json(jobfile,dict(info,job=job))
    with (OUT/'jobs.txt').open('a') as f:print(info['time'],shlex.join(cmd),msg,sep='\n',file=f)
if __name__=='__main__':
    with (OUT/'launch.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(int(sys.argv[1]),sys.argv[2]=='submit',int(sys.argv[3]) if len(sys.argv)>3 else 4)
