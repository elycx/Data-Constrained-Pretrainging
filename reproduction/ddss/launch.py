from spec import *
from datetime import datetime
import time
TAG='ddss12-'
TERM={'COMPLETED','FAILED','CANCELLED','OUT_OF_MEMORY','TIMEOUT','PREEMPTED','NODE_FAIL','BOOT_FAIL','DEADLINE'}
def ledger():
    out=subprocess.check_output(['sacct','-X','-n','-P','-u',os.environ['USER'],'-S','2026-12-12T21:57','-o','JobIDRaw,JobName%64,State%36,ElapsedRaw,TimelimitRaw,AllocTRES%100,Partition'],text=True)
    rows={p.stem:read(p) for p in (OUT/'jobs').glob('*.json')}
    for row in out.splitlines():
        jid,name,state,elapsed,mins,tres,part=row.split('|')
        if not name.startswith(TAG):continue
        trial,stage=name[len(TAG):].split('-')
        rows[jid]=dict(rows.get(jid,{}),id=jid,trial=trial,stage=stage,partition=part,limit=int(mins)*60,elapsed=int(elapsed),tres=tres,state=state.split()[0].rstrip('+'))
    return list(rows.values())
def active(r):return r['state'] not in TERM
def charged(r):return r['elapsed'] if r['tres'] else 0
def bound(rows):
    return sum(max(r['limit'],r['elapsed'])+90 if active(r) else charged(r) for r in rows)
def submit(rows,name,stage,mins,part):
    if bound(rows)+mins*60+90>CAP:raise ValueError('budget')
    assert not any(r['trial']==name and active(r) for r in rows)
    assert not (OUT/name/f'result_{stage}.json').exists()
    cmd=['sbatch','--parsable','-p',part,'--qos='+('normal' if part=='gpu' else 'dev'),'-N1','-n1','-c8','--mem=48G','--gres=gpu:h100:1','--no-requeue','-t',str(mins),'--signal=TERM@120','-J',TAG+name+'-'+stage,'-o','slurm-%j.out','--chdir',str(ROOT),'/cfs/software/slurm/session.sbatch','bash',str(SRC/'run.sh'),name,stage]
    jid=subprocess.check_output(cmd,text=True).strip().split(';')[0]
    assert jid.isdecimal()
    r=dict(id=jid,trial=name,stage=stage,state='PENDING',partition=part,command=cmd,log=str(ROOT/f'slurm-{jid}.out'),
           elapsed=0,limit=mins*60,tres='',submitted=datetime.now().astimezone().isoformat(),controller=sha(Path(__file__)))
    save(OUT/'jobs'/f'{jid}.json',r)
    rows.append(r)
    print('Submitted batch job',jid,name,stage,part,mins,flush=True)
def config(name,label,mods):
    cfg=dict(id=name,label=label,params=BASE|mods,plan=sha(OUT/'plan.json'))
    for n in range(114):
        for f in (0,.5,1):
            lr,wd=rates(cfg['params'],n,f)
            assert .001<=lr<2.1 and 0<wd<3,(name,n,f,lr,wd)
    f=OUT/name/'trial.json'
    if f.exists():assert read(f)==cfg
    else:save(f,cfg)
if __name__=='__main__':
    freeze()
    rows=ledger()
    for name,label in [('linear','linear 1-epoch M=1'),('original','original 2D+2S')]:
        config(name,label,{})
        if not any(r['trial']==name for r in rows):
            submit(rows,name,'full',250,'gpu')
