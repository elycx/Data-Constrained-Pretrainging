"""Rebuild only the required stable prefix and retain each of the 58 branch points."""
import argparse
import fcntl
import json
import math
import os
import random
import signal

from run import (ANCHORS, BASE, BULK, GROUP, IDS, OUT, PLAN, SRC, anchor_file,
                 atomic_json, configuration, decay, digest, identity, read)

MANIFEST = OUT/'rebuild_plan.json'
PROGRESS = OUT/'trunk_progress.json'
COMPLETE = OUT/'anchors.json'
RECOVERY = BULK/'prefix_resume.pt'


def schedule(p):
    lead = p['leading']
    steps = 0
    for i in range(IDS.stop):
        a = 0 if i==0 else lead + (i-1)*decay.E
        b = lead + i*decay.E
        yield i,a,b,steps
        steps += math.ceil((b-a)/240)


def preflight():
    cfg = configuration()
    assert cfg == read(PLAN)
    p = read(BASE)
    parts = list(schedule(p))
    assert parts[0][1]==0 and parts[-1][2]==cfg['arm']['trunk_rows']
    assert all(prev[2]==cur[1] for prev,cur in zip(parts,parts[1:]))
    for i,a,b,step in parts:
        assert b == identity(i,p)['row']
        assert step == (0 if i==0 else math.ceil(p['leading']/240)+(i-1)*21)
    manifest = dict(plan=digest(PLAN), anchors=str(ANCHORS), first=IDS.start,
                    last=IDS.stop-1, updates=parts[-1][3]+21, rows=parts[-1][2],
                    source={n:digest(SRC/n) for n in ('rebuild.py','rebuild.sh')})
    return p,manifest


def save(path,i,p,model,opt,steps,loss):
    import numpy as np
    import torch
    state = dict(identity=identity(i,p), model=model.state_dict(), optimizer=opt.state_dict(),
                 torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                 np_rng=np.random.get_state(), python_rng=random.getstate(),
                 job=os.environ['SLURM_JOB_ID'], updates=steps, train_nll=loss)
    tmp = path.with_suffix('.partial')
    with tmp.open('wb') as f:
        torch.save(state,f)
        f.flush()
        os.fsync(f.fileno())
    if path != RECOVERY and path.exists():
        raise FileExistsError(path)
    tmp.replace(path)


def verify_files(p,manifest):
    assert read(MANIFEST)==manifest
    if COMPLETE.exists():
        records=read(COMPLETE)
        assert records['manifest']==digest(MANIFEST)
        assert [r['anchor'] for r in records['anchors']]==list(IDS)
        for row in records['anchors']:
            assert anchor_file(row['anchor']).stat().st_size==row['bytes']>0
            assert row['row']==identity(row['anchor'],p)['row']
        return True
    return False


def train(p,manifest):
    import torch
    import worker
    from cycle_grid import runtime as rt
    rt.check_sources(p)
    assert torch.__version__==p['torch']
    worker.configure_data()
    signal.signal(signal.SIGTERM,rt.request_stop)
    ANCHORS.mkdir(parents=True,exist_ok=True)
    spec = dict(seed=p['seed'],depth=p['arch']['depth'],N=p['arch']['N'],
                wd=p['base_wd'],lr_multiplier=p['base_lr_multiplier'],transfer_epochs=p['transfer_epochs'])
    bundle = rt.build(spec, p['batch'])
    model,opt,_,loader = bundle
    assert len(loader.tokens)==decay.U and loader.ids(decay.E-1,1)==[decay.E-1]
    existing = [i for i in IDS if anchor_file(i).exists()]
    assert existing==list(IDS)[:len(existing)]
    last = -1
    if existing or RECOVERY.exists():
        path = anchor_file(existing[-1]) if existing else RECOVERY
        state = torch.load(path,map_location='cpu',weights_only=False)
        last = state['identity']['anchor']
        assert (last == existing[-1] if existing else 0 <= last < IDS.start)
        assert state['identity']==identity(last,p)
        rt.restore(state,model,opt)
        del state
    print('TRUNK_START',last,manifest,torch.__version__,torch.cuda.get_device_name(),
          'BF16',torch.cuda.is_bf16_supported(),flush=True)
    for i,a,b,steps in schedule(p):
        if i<=last:
            continue
        loss = worker.segment(bundle,a,b,GROUP,steps)
        updates = steps+math.ceil((b-a)/240)
        assert math.isfinite(loss)
        if i in IDS:
            save(anchor_file(i),i,p,model,opt,updates,loss)
        elif i%6==0 or i==IDS.start-1:
            save(RECOVERY,i,p,model,opt,updates,loss)
        progress = dict(job=os.environ['SLURM_JOB_ID'],segment=i,row=b,updates=updates,
                        anchors=max(0,i-IDS.start+1),last_batch_nll=loss)
        atomic_json(PROGRESS,progress)
        print('STABLE',i,'of',IDS.stop-1,progress,flush=True)
    records=[]
    for i in IDS:
        path=anchor_file(i)
        # Check each checkpoint's identity and optimizer state without allocating tensor storage.
        state=torch.load(path,map_location='meta',mmap=True,weights_only=False)
        assert state['identity']==identity(i,p) and state['model']
        states=list(state['optimizer']['state'].values())
        assert any('momentum_buffer' in s and 'second_momentum_buffer' in s for s in states)
        assert any('exp_avg' in s and 'exp_avg_sq' in s for s in states)
        assert state['updates']==math.ceil(p['leading']/240)+i*21
        records.append(dict(**state['identity'],job=state['job'],updates=state['updates'],
                            path=str(path),bytes=path.stat().st_size,train_nll=state['train_nll']))
        del state, states
    atomic_json(COMPLETE,dict(manifest=digest(MANIFEST),anchors=records))
    assert verify_files(p,manifest)
    print('STABLE_COMPLETE',len(records),'anchors',sum(r['bytes'] for r in records),'bytes',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['plan','train','verify'])
    args=cli.parse_args()
    p,manifest=preflight()
    if args.action=='plan' and not MANIFEST.exists():
        atomic_json(MANIFEST,manifest)
    assert read(MANIFEST)==manifest
    if args.action=='train':
        assert os.environ['SLURM_JOB_ID']
        with (OUT/'rebuild.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not verify_files(p,manifest):
                train(p,manifest)
            else:
                print('PRESERVE',COMPLETE)
    elif args.action=='verify':
        assert verify_files(p,manifest)
    else:
        print(json.dumps(manifest,indent=2))
