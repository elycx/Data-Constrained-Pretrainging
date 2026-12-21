"""Same 40% schedule, with the 12th through 17th 2+3 cycles held at stable LR."""
import os,fcntl,sys,gc
from pathlib import Path
from unittest.mock import patch
import period_starts as src
from period_starts import engine,read,atomic_json,digest,SPEC
out=src.DEST/'middle_stable'
packs=src.BULK.parent/'middle_stable'
ref=src.trials['40']
old=src.DEST/ref['key']
normal=engine.role
first,last=146,175
def role(c,i):
    if c['arm']=='stable' and first<=i<=last:return 'stable'
    return normal(c,i)
def config(arm):
    common=arm=='common'
    epochs=first-1 if common else ref['epochs']
    return dict(ref,arm=arm,key=ref['key']+'_'+arm,epochs=epochs,reuse=src.P if common else first-1,
        middle=[first,last],experiment=digest(Path(__file__)),
        flops=(SPEC['leading']+epochs*SPEC['rows_per_epoch'])*SPEC['arch']['row_flops'])
configs={k:config(k) for k in ('common','stable','control')}
def check():
    src.check()
    assert read(old/'config.json')==ref
    assert read(src.DEST/'midcycle/40/result.json')['plans']['all']['anchors']==list(range(first,last+1))
    prefix=src.BULK/'prefix/work'
    ptr=read(prefix/'restart.json')
    assert ptr['update']==68 and (prefix/f"restart_{ptr['slot']}.pt").stat().st_size>10**9
    for key,c in configs.items():
        stages=[role(c,i) for i in range(1,c['epochs']+1)]
        assert stages[:90]==['prefix']*90 and stages[90:145]==(['decay']*2+['stable']*3)*11
        if key!='common':
            assert stages[145:175]==(['stable']*30 if key=='stable' else (['decay']*2+['stable']*3)*6)
            assert stages[175:]==(['decay']*2+['stable']*3)*10+['decay']
            assert c['flops']==ref['flops']
    meta=dict(configs=configs,source=ref,storage=str(packs))
    path=out/'plan.json'
    if path.exists():assert read(path)==meta
    else:
        assert sys.argv[1]=='plan'
        out.mkdir(parents=True,exist_ok=True)
        packs.mkdir(parents=True,exist_ok=True)
        atomic_json(path,meta)

def snapshots(arm):
    group=read(out/arm/'complete.json')
    assert group['config']==configs[arm]
    return group['snapshots']

def initialize(arm,d,rt):
    import torch
    c=configs[arm]
    if arm=='common':
        src.initialize(c,d,rt)
    else:
        state=rt.saved_state(packs/'common')
        assert state['identity']==configs['common'] and state['completed']==145
        assert state['snapshots']==snapshots('common')
        state.update(identity=c,snapshots=[])
        torch.save(state,d/'work/restart_0.pt')
        atomic_json(d/'work/restart.json',dict(slot=0,update=145,row=SPEC['leading']+145*4883,snapshots=0))

def pool(arm):
    return [(src.BULK/'prefix',s) for s in read(src.DEST/'prefix/complete.json')['snapshots']]+[
        (packs/k,s) for k in ('common',arm) for s in snapshots(k)]

def run(arm):
    import torch
    from cycle_grid import runtime as rt
    assert os.environ['SLURM_JOB_ID'] and torch.cuda.is_bf16_supported()
    c=configs[arm]
    folder,d=out/arm,packs/arm
    for path in (folder,d,d/'work'):path.mkdir(exist_ok=True)
    with (folder/'lock').open('a+') as lock,patch.object(engine,'role',role):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (folder/'config.json').exists():atomic_json(folder/'config.json',c)
        assert read(folder/'config.json')==c
        if not (folder/'complete.json').exists():
            if not rt.restart_pointer(d):initialize(arm,d,rt)
            engine.train(c,folder,d)
        seq=snapshots(arm)
        assert [s['anchor'] for s in seq]==list(range(c['reuse']+1,c['epochs']+1))
        assert all(s['role']==role(c,s['anchor']) for s in seq)
        assert rt.restart_pointer(d)['update']==c['epochs']
        if arm=='common':
            refseq=read(old/'complete.json')['snapshots'][:77]
            matches=sum(all(a[t]['sha256']==b[t]['sha256'] for t in rt.SPLITS) for a,b in zip(seq,refseq,strict=True))
            atomic_json(folder/'compare.json',dict(matches=matches,total=len(seq)))
            print('COMMON READY',len(seq),'matching original',matches)
            return
        rows=pool(arm)
        assert len(rows)==226 and all(s['anchor']==i and s['role']==role(c,i) for i,(_,s) in enumerate(rows,1))
        if not (folder/'result.json').exists():
            gc.collect()
            torch.cuda.empty_cache()
            original=rt.read_snapshot
            def unpack(path,split,s):
                return original(rows[s['anchor']-1][0],split,s)
            with patch.object(rt,'read_snapshot',unpack):
                engine.score(dict(c,reuse=0),folder,d,[s for _,s in rows])
        r=read(folder/'result.json')
        assert r['config']==dict(c,reuse=0) and r['gap']<=1e-7 and len(r['weights'])==226
        assert abs(sum(read(folder/'rows.json'))/4882-r['validation_nll'])<1e-9
        print('VERIFIED',arm,r['validation_nll'],sum(r['weights'][145:175]))
if __name__=='__main__':
    check()
    if sys.argv[1]=='plan':
        for k,c in configs.items():print(k,c['reuse'],c['epochs'],c['flops'],sum(role(c,i)=='decay' for i in range(1,c['epochs']+1)))
    else:
        for a in sys.argv[1:]:run(a)
