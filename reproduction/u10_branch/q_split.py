"""Checkpoint one long 3e18 trajectory across allocations using our scratch slot."""
import datetime,fcntl,os,re,shlex,shutil,subprocess,sys,tempfile
from unittest.mock import patch
from pathlib import Path
from q_sweep import Sweep, large, base, ROOT, SRC, HOME, read, atomic_json, digest

class Saved(Exception):
    pass

def verify(slot,c):
    end=round(c['epochs']*.5)
    marker=read(slot/'marker.json')
    assert marker['key']==c['key'] and marker['completed']==end
    pointer=read(slot/'work/restart.json')
    assert pointer['snapshots']==pointer['update']==end
    assert (slot/'work'/f"restart_{pointer['slot']}.pt").stat().st_size>10**9
    for split in ('calib','val'):
        assert (slot/f'{split}.f32.zst').stat().st_size>0

def checkpoint(bulk,c,model,opt,i,b,snaps):
    from cycle_grid import runtime as rt
    assert i==len(snaps)==round(c['epochs']*.5)
    dst=large.SLOTS/c['key']
    large.SLOTS.mkdir(exist_ok=True,parents=True)
    free=int(os.getxattr(HOME,'ceph.quota.max_bytes'))-int(os.getxattr(HOME,'ceph.dir.rbytes'))
    packs=[rt.pack_path(bulk,s) for s in rt.SPLITS]
    assert free>sum(p.stat().st_size for p in packs)+3900000000,free
    with tempfile.TemporaryDirectory(dir=large.SLOTS,prefix='checkpoint_') as tmp:
        stage=Path(tmp)
        for path in packs:shutil.copyfile(path,stage/path.name)
        rt.save_state(stage,model,opt,c,i,b,snaps)
        atomic_json(stage/'marker.json',dict(completed=i,key=c['key'],job=os.environ['SLURM_JOB_ID']))
        verify(stage,c)
        stage.rename(dst)
    raise Saved

def run(exp,key,mode):
    c=exp.cases[key]
    assert not c['reuse'] and exp.big and os.environ['SLURM_JOB_ID']
    slot=exp.cache/'split'/key
    with patch.object(large,'OUT',exp.out),patch.object(large,'SLOTS',slot.parent),patch.object(large,'config',lambda k:exp.cases[k]),patch.object(large,'backup',checkpoint):
        if mode=='first':
            if not slot.exists():
                try:large.run(key)
                except Saved:pass
                else:raise RuntimeError('Missing checkpoint')
            verify(slot,c)
            atomic_json(exp.out/key/'split.json',read(slot/'marker.json'))
            print('VERIFIED split',key,read(slot/'marker.json'))
        else:
            assert mode=='last'
            verify(slot,c)
            large.run(key)

def submit(exp,key):
    path=exp.out/'jobs.json'
    c=exp.cases[key]
    assert not c['reuse'] and exp.big and not (exp.out/key/'result.json').exists()
    assert read(exp.out/key/'config.json')==c
    with (exp.out/'submit.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs=read(path)
        prev=next(j for j in reversed(jobs) if jobs[j]['key']==key)
        state=subprocess.check_output(['sacct','-X','-j',prev,'-nP','-o','State'],text=True).strip().split()[0]
        assert state in ('PREEMPTED','FAILED','TIMEOUT','NODE_FAIL','CANCELLED')
        dep=[]
        for mode in ['first','last']:
            if mode=='first' and (exp.cache/'split'/key/'marker.json').exists():
                verify(exp.cache/'split'/key,c)
                continue
            cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c8','--mem=64G','--gres=gpu:h100:1',
                 '-t','148','--no-requeue','-J',f'{key}_{mode}','-o','slurm-%j.out',*dep,
                 '/cfs/software/slurm/session.sbatch','bash','reproduction/u10_branch/q_split.sh',exp.out.name,key,mode]
            rec=dict(key=key,part=mode,command=cmd,time=datetime.datetime.now().astimezone().isoformat(),
                     git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),files=exp.sources,
                     split_files={k:digest(SRC/k) for k in ['q_split.sh','q_split.py']},
                     environment='llmenv + .venv, torch 2.14.0+cu130 H100 BF16',config_sha256=digest(exp.out/key/'config.json'))
            msg=subprocess.check_output(cmd,cwd=ROOT,text=True).strip()
            jid=re.fullmatch(r'Submitted batch job (\d+)',msg).group(1)
            rec['log']=str(ROOT/f'slurm-{jid}.out')
            jobs[jid]=rec
            atomic_json(path,jobs)
            with (exp.out/'jobs.txt').open('a') as f:print(rec['time'],shlex.join(cmd),msg,rec['log'],sep='\n',file=f)
            print(msg,key,mode)
            dep=['--dependency=afterok:'+jid,'--kill-on-invalid-dep=yes']

def status(exp):
    path=exp.out/'jobs.json'
    jobs=read(path)
    data=subprocess.check_output(['sacct','-X','-nP','-j',','.join(jobs),
        '--format=JobID,State%30,ElapsedRaw,AllocTRES%120,ExitCode,Start,End,NodeList'],text=True)
    (exp.out/'accounting.txt').write_text('JobID|State|ElapsedRaw|AllocTRES|ExitCode|Start|End|NodeList\n'+data)
    rows=[]
    for line in data.splitlines():
        jid,state,t,res,code,start,end,node=line.split('|')
        job=jobs[jid];key=job['key'];folder=exp.out/key
        path=Path(job['log'])
        log=path.read_text() if path.exists() else ''
        ep=[l.split() for l in log.splitlines() if l.startswith('EPOCH ')]
        m=read(folder/'config.json')['epochs']
        half=job.get('part')=='first'
        if half:m=round(m*.5)
        eta=''
        if len(ep)>3 and state=='RUNNING':
            dt=(int(ep[-1][-1])-int(ep[0][-1]))/(len(ep)-1)
            eta=datetime.datetime.fromtimestamp(int(ep[-1][-1])+dt*(m-int(ep[-1][1]))+120).strftime('%H:%M')
        cal=''
        if state=='COMPLETED':
            assert code=='0:0' and 'succeeded' in log
            if half:
                assert 'VERIFIED split' in log and read(folder/'split.json')['job']==jid
            elif key!='prefix':
                r=read(folder/'result.json')
                assert r['job']==jid and 'VERIFIED '+key in log
                cal=r['calibration_nll']
        rows.append(dict(job=jid,key=key,state=state,seconds=int(t),epoch=ep[-1][1] if ep else 0,eta=eta,cal=cal))
        print(jid,key,state,rows[-1]['epoch'],eta,cal or (log.splitlines()[-1][:100] if log else ''))
    import q08_report as common
    with patch.object(common,'OUT',exp.out):common.write_csv('progress.csv',rows)

if __name__=='__main__':
    exp=Sweep(sys.argv[1])
    if sys.argv[2]=='status':status(exp)
    elif sys.argv[3]=='submit':submit(exp,sys.argv[2])
    else:run(exp,*sys.argv[2:])
