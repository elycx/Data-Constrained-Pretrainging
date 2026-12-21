"""15-hour extension of the periodic single-trajectory search; preserves launch identities."""
import argparse,os,time,math,sys
from pathlib import Path
from unittest.mock import patch
import period2h as engine
from period2h import DEST,BULK,INITIAL,read,atomic_json,digest,basepath,config,role,old

# Reserve the last few minutes for final verification.
DEADLINE=1797568860
STOP=DEADLINE-210
engine.STOP=STOP
SCRATCH=BULK/'scratch15'
EXT=DEST/'extension.json'
SRC=Path(__file__).parent
INITIAL_V=[(*v,0) for v in INITIAL]


def make(v):
    v=tuple(v)
    c=config(v[:6])
    if v in INITIAL_V:
        assert c==read(DEST/'initial.json')['configs'][INITIAL_V.index(v)]
        return c
    d,l,w,start,n,m,seed=v
    assert 8<=d<=12 and 65<=l<=140 and 45<=w<=110 and seed in (0,1,2,3)
    if seed:
        c.update(seed=seed,key=c['key']+f'_s{seed}',reuse=0)
    c.update(extension=digest(Path(__file__)))
    return c


def plan():
    original=read(DEST/'initial.json')
    assert [make(v) for v in INITIAL_V]==original['configs']
    obj=dict(first_launch=digest(DEST/'initial.json'),deadline=DEADLINE,training_stop=STOP,
             start=1797514910,device='llmenv + .venv H100 SDPA',sources={s:digest(SRC/s) for s in
             ('period2h.py','period15.py','period15.sh')},versions={str(d):digest(basepath(d)) for d in range(8,13)},
             objective='minimize full-budget joint calibration NLL; validation never used to propose',
             seed_policy='search on seed 0; repeat promising configurations on other seeds',
             outputs='Per-snapshot metadata and NLLs, full fitted weights, validation rows. Extra rounds use transient token packs.')
    if EXT.exists():
        assert read(EXT)==obj
    else:
        atomic_json(EXT,obj)


def train(v):
    plan()
    c=make(v)
    assert os.environ['SLURM_JOB_ID'] and time.time()<STOP
    if tuple(v) in INITIAL_V:
        engine.trial(c)
        return
    from cycle_grid import runtime as rt
    original=rt.build
    def build(spec,batch):
        return original(dict(spec,seed=c['seed']),batch)
    # Keep restart slots on shared project storage. Only transient packs live on CFS.
    temp=SCRATCH/c['key']
    temp.mkdir(parents=True,exist_ok=True)
    work=DEST/'work15'/c['key']
    work.mkdir(parents=True,exist_ok=True)
    if not (temp/'work').exists():
        (temp/'work').symlink_to(work,target_is_directory=True)
    assert (temp/'work').resolve()==work.resolve()
    with patch.object(engine,'BULK',SCRATCH),patch.object(rt,'build',build):
        engine.trial(c)
    folder=DEST/c['key']
    result=read(folder/'result.json')
    assert result['config']==c and result['gap']<=1e-7
    assert abs(sum(read(folder/'rows.json'))/4882-result['validation_nll'])<1e-8
    assert len(result['weights'])==c['epochs']
    assert read(folder/'complete.json')['config']==c
    # Only the two temporary prediction buffers from this extension can be released.
    for split in ('val','calib'):
        rt.pack_path(temp,split).unlink(missing_ok=True)


if __name__=='__main__':
    if sys.argv[1]=='plan':
        plan()
        for v in INITIAL_V+[(9,100,70,56,2,2,1),(8,100,70,72,1,1,0)]:
            print(make(v)['key'])
    else:
        assert sys.argv[1]=='trial' and len(sys.argv)==9
        train(list(map(int,sys.argv[2:])))
