"""Compare the 30% and 40% 2+3 starts, sharing all updates before the first change."""
import fcntl, gc, os, sys
from pathlib import Path
from unittest.mock import patch
import period2h as engine
from period2h import atomic_json, read, digest, basepath

DEST=engine.DEST.parent/'u10_periodic_starts'
BULK=engine.BULK.parent/'period_starts'
REF=DEST.parent/'u10_periodic_decay'/'d9_l140_w60_p113_n2_m3'
OLD=engine.DEST/REF.name
BASE=engine.config((9,140,60,113,2,3))
SPEC=read(basepath(9))
P=round(.3*BASE['epochs'])
HASH=digest(Path(__file__))
def make(percent):
    start=round(percent*BASE['epochs']/100)
    return dict(engine.config((9,140,60,start,2,3)),reuse=P,percent=percent,wrapper=HASH)
trials={str(s):make(s) for s in [30,40]}
prefix=dict(BASE,key='prefix',epochs=P,start=P,n=0,m=0,wrapper=HASH,
            prefix_epochs=trials['30']['prefix_epochs'],
            flops=(SPEC['leading']+P*4883)*SPEC['arch']['row_flops'])
engine.STOP=float('inf')

def check():
    assert P==68 and trials['40']['start']==90
    for path in [REF,OLD]:
        c=read(path/'result.json')['config']
        assert all(c[k]==v for k,v in BASE.items())
    for c in trials.values():
        assert all(c[k]==v for k,v in BASE.items() if k not in ('reuse','key','start','prefix_epochs'))
        r=['prefix']*c['start']+(['decay']*2+['stable']*3)*46
        assert [engine.role(c,i) for i in range(1,227)]==r[:226]
    meta=dict(prefix=prefix,trials=trials,ref=str(REF),old=str(OLD),packs=str(BULK))
    path=DEST/'plan.json'
    if path.exists():assert read(path)==meta
    else:
        assert sys.argv[1]=='plan'
        DEST.mkdir(exist_ok=True)
        BULK.mkdir(exist_ok=True)
        atomic_json(path,meta)

def initialize(c,bulk,rt):
    import torch
    state=rt.saved_state(BULK/'prefix')
    assert state['identity']==prefix and state['completed']==P
    assert state['snapshots']==read(DEST/'prefix/complete.json')['snapshots']
    state.update(identity=c,snapshots=[])
    torch.save(state,bulk/'work/restart_0.pt')
    atomic_json(bulk/'work/restart.json',dict(slot=0,update=P,row=SPEC['leading']+4883*P,snapshots=0))

def run(c):
    import torch
    from cycle_grid import runtime as rt
    assert os.environ['SLURM_JOB_ID'] and torch.cuda.is_bf16_supported()
    folder,bulk=DEST/c['key'],BULK/c['key']
    for d in (folder,bulk,folder/'work'):d.mkdir(exist_ok=True)
    with (folder/'lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (bulk/'work').exists():(bulk/'work').symlink_to(folder/'work',target_is_directory=True)
        assert (bulk/'work').resolve()==(folder/'work').resolve()
        if not (folder/'config.json').exists():atomic_json(folder/'config.json',c)
        assert read(folder/'config.json')==c
        if not (folder/'complete.json').exists():
            if c['reuse'] and not rt.restart_pointer(bulk):initialize(c,bulk,rt)
            engine.train(c,folder,bulk)
        group=read(folder/'complete.json')
        assert group['config']==c and len(group['snapshots'])==c['epochs']-c['reuse']
        if not c['reuse']:
            assert rt.restart_pointer(bulk)['update']==P
            print('PREFIX READY',P)
            return
        seq=read(DEST/'prefix/complete.json')['snapshots']+group['snapshots']
        assert len(seq)==226
        assert [s['anchor'] for s in seq]==list(range(1,227))
        assert all(s['role']==engine.role(c,s['anchor']) for s in seq)
        if not (folder/'result.json').exists():
            gc.collect()
            torch.cuda.empty_cache()
            original=rt.read_snapshot
            def read_pack(path,split,s):
                return original(BULK/'prefix' if s['anchor']<=P else path,split,s)
            with patch.object(rt,'read_snapshot',read_pack):
                engine.score(dict(c,reuse=0),folder,bulk,seq)
        result=read(folder/'result.json')
        assert result['config']==dict(c,reuse=0) and result['gap']<=1e-7
        assert len(result['weights'])==226 and abs(sum(result['weights'])-1)<1e-9
        assert abs(sum(read(folder/'rows.json'))/4882-result['validation_nll'])<1e-8
        for i in (0,1):(bulk/'work'/f'restart_{i}.pt').unlink(missing_ok=True)
        print('VERIFIED',c['key'])

if __name__=='__main__':
    check()
    arg=sys.argv[1]
    if arg=='plan':
        for s,c in trials.items():
            print(c['key'],c['prefix_epochs'],c['flops'],sum(engine.role(c,i)=='decay' for i in range(1,227)))
    elif arg=='prefix':run(prefix)
    else:run(trials[arg])
