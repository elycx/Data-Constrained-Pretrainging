"""Extend decay continuously across 2 or 3 epochs on each saved stable state."""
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

ROOT = OUT/'length'
SPEC = ROOT/'design.json'
# Contiguous, disjoint anchor ranges. Each job is a serial single-GPU trainer.
TASKS = [(n, list(IDS)[j*len(IDS)//n:(j+1)*len(IDS)//n])
         for n in (2,3) for j in range(n)]
E = decay.E


def layout(n, anchor, epoch):
    # Use the previous fixed boundary routine with disjoint random streams.
    assert anchor in IDS and 1 <= epoch <= n
    return fixed_layout(10000*n + 10*anchor + epoch)


def rates(n, epoch, begin):
    end = (epoch-1)*E + min(E, begin+240)
    t = (end-240)/(n*E-240)
    return decay.LR*(1-.92*t), decay.WD*(.70+.30*t)


def design():
    assert old.design() == read(old.SPEC)
    cfg = read(PLAN)
    baseline = old.predictions('fixed100')[1]
    assert all(s['retain']==1 and s['shift']==0 for s in baseline)
    seeds = {s['shuffle_seed'] for s in baseline}
    orders = set()
    entries = []
    canonical = [(a,min(a+decay.L,decay.U)) for a in range(0,decay.U,decay.L)]
    for n in (1,2,3):
        schedule = [rates(n,e,b) for e in range(1,n+1) for b in range(0,E,240)]
        assert len(schedule)==21*n and schedule[0]==decay.rates(0)
        assert schedule[-1]==decay.rates(E-1)
        assert all(a>c and b<d for (a,b),(c,d) in zip(schedule,schedule[1:]))
        if n==1:
            assert schedule==[decay.rates(b) for b in range(0,E,240)]
            continue
        assert [i for length,part in TASKS if length==n for i in part]==list(IDS)
        for i in IDS:
            for e in range(1,n+1):
                seed, shift, spans = layout(n,i,e)
                assert shift==0 and sorted(spans)==canonical
                h = hashlib.sha256(str(spans).encode()).hexdigest()
                assert seed+1 not in seeds and h not in orders
                seeds.add(seed+1)
                orders.add(h)
                entries.append(dict(length=n,anchor=i,epoch=e,shuffle_seed=seed+1,order_sha256=h))
    assert len(entries)==290
    return dict(prior_design=digest(old.SPEC),group=cfg['group'],tasks=TASKS_JSON,
                retain=1.,shift=0,targets_per_epoch=decay.U,updates_per_epoch=21,
                schedule='linear LR 1 -> .08 and WD .70 -> 1 over entire branch by rows',
                total_flops={str(n):cfg['stable_flops']+n*cfg['decay_flops'] for n in (1,2,3)},
                new_flops=5*cfg['decay_flops'],snapshots=entries,
                sources={f:digest(SRC/f) for f in ('length.py','length.sh')},
                inputs={f:digest(old.ROOT/f/'complete.json') for f in ('stable','fixed100')})


TASKS_JSON = [dict(length=n,anchors=part) for n,part in TASKS]


def folder(j):
    return ROOT/f'length{TASKS[j][0]}'/f'part{j}'


def check(j, data, complete=True):
    n, anchors = TASKS[j]
    assert data['identity']==dict(design=digest(SPEC),task=j)
    rows=data['snapshots']
    expected=[(a,e) for a in anchors for e in range(1,n+1)]
    assert len(rows)%n==0 and (not complete or len(rows)==len(expected))
    assert [(s['anchor'],s['epoch']) for s in rows]==expected[:len(rows)]
    seeds={(r['anchor'],r['epoch']):r['shuffle_seed'] for r in read(SPEC)['snapshots'] if r['length']==n}
    for s in rows:
        assert s['shuffle_seed']==seeds[s['anchor'],s['epoch']]
        assert s['shift']==0 and s['retain']==1 and s['length']==n
        assert s['updates']==21 and s['targets']==decay.U
        assert s['moments']==baseline_moments()
    return rows


def baseline_moments():
    return old.predictions('fixed100')[1][0]['moments']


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
    n,anchors=TASKS[j]
    dest=folder(j)
    progress=dest/'progress.json'
    data=read(progress) if progress.exists() else dict(identity=dict(design=digest(SPEC),task=j),snapshots=[])
    snaps=check(j,data,False)
    rt.trim_pack(dest,snaps)
    print('START',j,n,anchors,len(snaps),torch.cuda.get_device_name(),torch.__version__,flush=True)
    with tempfile.TemporaryDirectory(dir=os.getenv('SLURM_TMPDIR')) as tmp:
        for i in anchors[len(snaps)//n:]:
            if rt.STOP:
                raise SystemExit(75)
            state=torch.load(anchor_file(i),map_location='cpu',weights_only=False)
            assert state['identity']==identity(i,p) and state['updates']==17+i*21
            rt.restore(state,model,opt)
            del state
            for epoch in range(1,n+1):
                # Reuse the original one-pass update loop, keeping the optimizer live.
                with patch.object(decay,'layout',lambda a: layout(n,a,epoch)), \
                     patch.object(decay,'rates',lambda b: rates(n,epoch,b)), \
                     patch.object(decay,'halve_first_moments',keep_moments):
                    meta=decay.train(bundle,i)
                meta.pop('split_seed')
                meta.update(length=n,epoch=epoch,role='end' if epoch==n else 'intermediate',
                            retain=1.,job=os.environ['SLURM_JOB_ID'],cumulative_updates=21*epoch,
                            start_rates=rates(n,epoch,0),end_rates=rates(n,epoch,E-1))
                meta.update({s:rt.evaluation(compiled,p['batch'],dest,Path(tmp),s) for s in rt.SPLITS})
                model.train()
                snaps.append(meta)
                print('SNAPSHOT',i,epoch,'/',n,'seed',meta['shuffle_seed'],'val',meta['val']['nll'],flush=True)
            # Only commit a complete branch. Retry replays any unfinished branch.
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
    print('Verified anchors, 290 distinct shuffle seeds and permutations, continuous schedules.',obj['total_flops'])
    if args.mode=='train':
        assert os.environ['SLURM_JOB_ID']
        dest=folder(args.task)
        dest.mkdir(parents=True,exist_ok=True)
        with (dest/'run.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (dest/'complete.json').exists():
                train(args.task)
            check(args.task,read(dest/'complete.json'))
