"""Three consecutive, one-epoch decay cycles per anchor. Short arms are prefixes."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import signal
import tempfile
from unittest.mock import patch

import ablation as old
from ablation import (BASE, IDS, OUT, PLAN, SRC, anchor_file, atomic_json, decay,
                      digest, identity, read, fixed_layout, keep_moments)

ROOT = OUT/'cycles'
SPEC = ROOT/'design.json'
CYCLES = (1,2,3)
TASKS = [list(IDS)[j*len(IDS)//3:(j+1)*len(IDS)//3] for j in range(3)]
SCHEDULE = [list(decay.rates(b)) for b in range(0,decay.E,240)]


def layout(anchor,cycle):
    assert anchor in IDS and cycle in CYCLES
    # Cycle 1 replays the previous fixed100 seed. No seed depends on a horizon.
    return fixed_layout(anchor + (cycle-1)*1000)


def design():
    assert old.design()==read(old.SPEC)
    assert [i for part in TASKS for i in part]==list(IDS)
    assert len(SCHEDULE)==21
    assert all(l>l2 and w<w2 for (l,w),(l2,w2) in zip(SCHEDULE,SCHEDULE[1:]))
    assert abs(SCHEDULE[0][0]/decay.LR-1)<1e-12 and abs(SCHEDULE[-1][0]/decay.LR-.08)<1e-12
    assert abs(SCHEDULE[0][1]/decay.WD-.70)<1e-12 and SCHEDULE[-1][1]==decay.WD
    cfg=read(PLAN)
    baseline=old.predictions('fixed100')[1]
    entries=[]
    canonical=[(a,min(a+decay.L,decay.U)) for a in range(0,decay.U,decay.L)]
    for i,ref in zip(IDS,baseline,strict=True):
        for e in CYCLES:
            seed,shift,spans=layout(i,e)
            assert shift==0 and sorted(spans)==canonical
            if e==1:
                assert ref['shuffle_seed']==seed+1 and ref['retain']==1 and ref['shift']==0
            entries.append(dict(anchor=i,epoch=e,shuffle_seed=seed+1,
                                order_sha256=hashlib.sha256(str(spans).encode()).hexdigest()))
    for key in ('shuffle_seed','order_sha256'):
        assert len({r[key] for r in entries})==174
    return dict(prior=digest(old.SPEC),group=cfg['group'],tasks=TASKS,retain=1.,shift=0,
                targets_per_cycle=decay.U,updates_per_cycle=21,lr_wd_each_cycle=SCHEDULE,
                total_flops={str(n):cfg['stable_flops']+n*cfg['decay_flops'] for n in CYCLES},
                new_flops=3*cfg['decay_flops'],snapshots=entries,
                sources={f:digest(SRC/f) for f in ('cycles.py','cycles.sh','decay.py','ablation.py')},
                inputs={f:digest(old.ROOT/f/'complete.json') for f in ('stable','fixed100')})


def folder(j):
    return ROOT/f'part{j}'


def check(j,data,complete=True):
    assert data['identity']==dict(design=digest(SPEC),task=j)
    rows=data['snapshots']
    exp=[r for r in read(SPEC)['snapshots'] if r['anchor'] in TASKS[j]]
    assert len(rows)%3==0 and len(rows)<=len(exp) and (not complete or len(rows)==len(exp))
    ref=old.predictions('fixed100')[1]
    for s,r in zip(rows,exp[:len(rows)],strict=True):
        assert all(s[k]==r[k] for k in ('anchor','epoch','shuffle_seed'))
        assert s['shift']==0 and s['retain']==1 and s['updates']==21 and s['targets']==decay.U
        assert s['moments']==ref[s['anchor']-IDS.start]['moments']
        assert s['cumulative_updates']==21*s['epoch'] and s['schedule_verified']
    return rows


def train(j):
    import torch
    import worker
    from cycle_grid import runtime as rt
    p=read(BASE)
    rt.check_sources(p)
    assert torch.__version__==p['torch']
    worker.configure_data()
    signal.signal(signal.SIGTERM,rt.request_stop)
    spec=dict(seed=p['seed'],depth=p['arch']['depth'],N=p['arch']['N'],wd=p['base_wd'],
              lr_multiplier=p['base_lr_multiplier'],transfer_epochs=p['transfer_epochs'])
    bundle=rt.build(spec,p['batch'])
    model,opt,compiled,loader=bundle
    assert len(loader.tokens)==decay.U
    dest=folder(j)
    progress=dest/'progress.json'
    data=read(progress) if progress.exists() else dict(identity=dict(design=digest(SPEC),task=j),snapshots=[])
    snaps=check(j,data,False)
    rt.trim_pack(dest,snaps)
    print('START',j,TASKS[j],len(snaps),torch.cuda.get_device_name(),torch.__version__,flush=True)
    rate=decay.rates
    with tempfile.TemporaryDirectory(dir=os.getenv('SLURM_TMPDIR')) as tmp:
        for i in TASKS[j][len(snaps)//3:]:
            if rt.STOP:
                raise SystemExit(75)
            state=torch.load(anchor_file(i),map_location='cpu',weights_only=False)
            assert state['identity']==identity(i,p) and state['updates']==17+i*21
            rt.restore(state,model,opt)
            del state
            for e in CYCLES:
                observed=[]
                def trace(begin):
                    pair=rate(begin)
                    observed.append(list(pair))
                    return pair
                # Start the same 21-step schedule again, carrying all optimizer state.
                with patch.object(decay,'layout',lambda a: layout(a,e)), \
                     patch.object(decay,'rates',trace), \
                     patch.object(decay,'halve_first_moments',keep_moments):
                    meta=decay.train(bundle,i)
                assert observed==SCHEDULE
                meta.pop('split_seed')
                meta.update(epoch=e,role='cycle_end',retain=1.,job=os.environ['SLURM_JOB_ID'],
                            cumulative_updates=21*e,schedule_verified=True)
                meta.update({s:rt.evaluation(compiled,p['batch'],dest,Path(tmp),s) for s in rt.SPLITS})
                model.train()
                snaps.append(meta)
                print('SNAPSHOT',i,e,'seed',meta['shuffle_seed'],'val',meta['val']['nll'],flush=True)
            atomic_json(progress,data)
    check(j,data)
    atomic_json(dest/'complete.json',data)
    print('COMPLETE',j,len(snaps),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['plan','train'])
    ap.add_argument('task',nargs='?',type=int,choices=range(len(TASKS)))
    args=ap.parse_args()
    obj=design()
    if args.mode=='plan' and not SPEC.exists():
        atomic_json(SPEC,obj)
    assert read(SPEC)==obj
    print('Verified 58 anchors, 174 unique permutations, identical 21-step schedule per cycle.',obj['total_flops'])
    if args.mode=='train':
        assert os.environ['SLURM_JOB_ID']
        dest=folder(args.task)
        dest.mkdir(parents=True,exist_ok=True)
        with (dest/'run.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (dest/'complete.json').exists():
                train(args.task)
            check(args.task,read(dest/'complete.json'))
