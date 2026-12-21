"""Six high-decay schedules from one cached warmup and stable prefix."""
import fcntl, os, sys
from pathlib import Path
from unittest.mock import patch
import period2h as engine
from period2h import read, atomic_json, digest, basepath
DEST=engine.DEST.parent/'u10_periodic_decay'
BULK=engine.BULK.parent/'period_decay'
REF=engine.DEST/'d9_l140_w60_p113_n2_m3'
PATTERNS=[(2,1),(4,1),(8,1),(4,2),(6,2),(4,0)]
P=113
BASE=engine.config((9,140,60,P,2,3))
BASE['wrapper']=digest(Path(__file__))
plan=read(basepath(9))
prefix=dict(BASE,key='prefix',epochs=P,n=0,m=0,flops=(plan['leading']+P*4883)*plan['arch']['row_flops'])
configs=[dict(BASE,key=f'd9_l140_w60_p113_n{n}_m{m}',n=n,m=m,reuse=P) for n,m in PATTERNS]
engine.STOP=float('inf')  # New Slurm allocations have independent time limits.

def check():
    ref=read(REF/'config.json')
    assert all(v==ref[k] for k,v in BASE.items() if k!='wrapper')
    assert BASE['epochs']==226 and BASE['seed']==0 and ref['start']==P
    for c in configs:
        n,m=c['n'],c['m']
        pattern=['decay']*n+['stable']*m
        expected=['prefix']*P+(pattern*P)[:226-P]
        assert [engine.role(c,i) for i in range(1,227)]==expected
    meta=dict(prefix=prefix,configs=configs,reference=str(REF),pack_dir=str(BULK))
    file=DEST/'plan.json'
    if file.exists():
        assert read(file)==meta
    else:
        assert sys.argv[1]=='plan'
        DEST.mkdir(exist_ok=True)
        BULK.mkdir(exist_ok=True)
        atomic_json(file,meta)

def init_suffix(c,bulk,rt):
    import torch
    state=rt.saved_state(BULK/'prefix')
    assert state['identity']==prefix and state['completed']==P
    assert state['snapshots']==read(DEST/'prefix/complete.json')['snapshots']
    # The shared packs remain read-only. Store only new snapshot offsets after P.
    state.update(identity=c,snapshots=[])
    work=bulk/'work'
    torch.save(state,work/'restart_0.pt')
    atomic_json(work/'restart.json',dict(slot=0,update=P,row=plan['leading']+4883*P,snapshots=0))

def run(c):
    import torch,gc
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
            if c['reuse'] and not rt.restart_pointer(bulk):init_suffix(c,bulk,rt)
            engine.train(c,folder,bulk)
        group=read(folder/'complete.json')
        assert group['config']==c and len(group['snapshots'])==P
        if not c['reuse']:
            assert rt.restart_pointer(bulk)['update']==P
            ref=read(REF/'complete.json')['snapshots'][:P]
            print('PREFIX',P,'matching hashes',sum(all(s[x]['sha256']==r[x]['sha256'] for x in rt.SPLITS)
                for s,r in zip(group['snapshots'],ref,strict=True)))
            return
        if not (folder/'result.json').exists():
            gc.collect()
            torch.cuda.empty_cache()
            snaps=read(DEST/'prefix/complete.json')['snapshots']+group['snapshots']
            original=rt.read_snapshot
            def read_pack(path,split,s):
                return original(BULK/'prefix' if s['anchor']<=P else path,split,s)
            # Present the full 226-point pool to the unmodified joint scorer.
            with patch.object(rt,'read_snapshot',read_pack):
                engine.score(dict(c,reuse=0),folder,bulk,snaps)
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
        print(DEST,BULK,[(c['key'],sum(engine.role(c,i)=='decay' for i in range(1,227))) for c in configs])
    elif arg=='prefix':run(prefix)
    else:
        assert arg in [str(i) for i in range(len(configs))]
        run(configs[int(arg)])
