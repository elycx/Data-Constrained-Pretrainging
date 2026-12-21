"""One consistent D10 trajectory and all cycle prefixes needed at fixed 1e18 FLOPs."""
import argparse
import fcntl
import hashlib
import os
import signal
import tempfile
from pathlib import Path
from unittest.mock import patch

import cycles
import rebuild
import suffix
from run import BASE, BULK, GROUP, SRC, read, digest, atomic_json, identity, decay
from ablation import fixed_layout, keep_moments

ROOT=suffix.ROOT/'full'
SPEC=ROOT/'design.json'
STORE=BULK/'suffix_full'
STAGES=[list(range(a,min(a+45,180))) for a in (1,46,91,136)]
TASKS=[part for stage in STAGES for part in (stage[:22],stage[22:])]
ARMS=[arm for n in (1,2,3) for arm in suffix.arms(n)]
DEPTH={i:max(r['length'] for r in ARMS if r['first']<=i<=r['last']) for i in range(1,180)}
KEEP={s[-1] for s in STAGES}


def layout(i,e):
    return fixed_layout(i+(e-1)*1000)


def pairs(role,j):
    if role=='stable':
        return [(i,0) for i in STAGES[j]]
    return [(i,e) for i in TASKS[j] for e in range(1,DEPTH[i]+1)]


def state_file(i):
    return STORE/('boundaries' if i in KEEP else 'temporary')/f'state_{i:03d}.pt'


def design():
    assert cycles.design()==read(cycles.SPEC)
    p=read(BASE)
    assert len(ARMS)==195 and [i for part in TASKS for i in part]==list(range(1,180))
    permutations=set()
    seeds={}
    canonical=[(a,min(a+decay.L,decay.U)) for a in range(0,decay.U,decay.L)]
    for j in range(len(TASKS)):
        for i,e in pairs('branch',j):
            seed,shift,spans=layout(i,e)
            assert shift==0 and sorted(spans)==canonical
            if i in cycles.IDS:
                assert (seed,shift,spans)==cycles.layout(i,e)
            h=hashlib.sha256(str(spans).encode()).hexdigest()
            assert h not in permutations and str(seed+1) not in seeds
            permutations.add(h)
            seeds[str(seed+1)]=[i,e]
    assert len(seeds)==sum(DEPTH.values())
    return dict(base=digest(BASE),cycles=digest(cycles.SPEC),group=GROUP,stages=STAGES,tasks=TASKS,
                schedule=cycles.SCHEDULE,shuffle_seeds=seeds,arms=ARMS,storage=str(STORE),
                train_flops=(p['leading']+(179+sum(DEPTH.values()))*decay.E)*p['arch']['row_flops'],
                sources={f:digest(SRC/f) for f in ('suffix_full.py','suffix_full.sh','suffix.py','rebuild.py')})


def check(role,j,data,complete=True):
    assert data['identity']==dict(design=digest(SPEC),role=role,task=j)
    rows=data['snapshots']
    target=pairs(role,j)
    assert [(s['anchor'],s['epoch']) for s in rows]==target[:len(rows)]
    if complete:
        assert len(rows)==len(target)
    if role=='branch':
        for s in rows:
            i,e=s['anchor'],s['epoch']
            assert s['shuffle_seed']==10000001+2*(i+(e-1)*1000)
            assert s['targets']==decay.U and s['updates']==21 and s['retain']==1 and s['shift']==0
        if rows:
            assert rows[-1]['epoch']==DEPTH[rows[-1]['anchor']]
    return rows


def predictions(role,j):
    d=STORE/f'{role}{j}'
    rows=check(role,j,read(d/'complete.json'))
    for split in ('calib','val'):
        end=0
        for s in rows:
            assert s[split]['offset']==end
            end+=s[split]['bytes']
        assert (d/f'{split}.f32.zst').stat().st_size==end
    return d,rows


def train(role,j,d):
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
    progress=d/'progress.json'
    job=os.environ['SLURM_JOB_ID']
    data=read(progress) if progress.exists() else dict(identity=dict(design=digest(SPEC),role=role,task=j),snapshots=[])
    snaps=check(role,j,data,False)
    rt.trim_pack(d,snaps)
    print('START',role,j,len(snaps),torch.cuda.get_device_name(),torch.__version__,flush=True)

    def restore(i):
        state=torch.load(state_file(i),map_location='cpu',weights_only=False)
        assert state['identity']==identity(i,p) and state['updates']==17+21*i
        rt.restore(state,model,opt)
        return state['train_nll']

    with tempfile.TemporaryDirectory(dir=os.getenv('SLURM_TMPDIR')) as tmp:
        def evaluate(meta):
            meta.update(job=job)
            meta.update({split:rt.evaluation(compiled,p['batch'],d,Path(tmp),split) for split in rt.SPLITS})
            model.train()
            snaps.append(meta)
            print('SNAP',role,meta['anchor'],meta['epoch'],len(snaps),'of',len(pairs(role,j)),flush=True)
        if role=='stable':
            last=snaps[-1]['anchor'] if snaps else STAGES[j][0]-1
            if last:
                restore(last)
            else:
                worker.segment(bundle,0,p['leading'],GROUP,0)
            for i in STAGES[j][len(snaps):]:
                if rt.STOP:
                    raise SystemExit(75)
                path=state_file(i)
                if path.exists():
                    loss=restore(i)
                else:
                    b=p['leading']+i*decay.E
                    loss=worker.segment(bundle,b-decay.E,b,GROUP,17+(i-1)*21)
                    rebuild.save(path,i,p,model,opt,17+i*21,loss)
                evaluate(dict(anchor=i,epoch=0,role='stable',train_nll=loss))
                atomic_json(progress,data)
        else:
            predictions('stable',j//2)
            done={s['anchor'] for s in snaps}
            rate=decay.rates
            for i in TASKS[j]:
                if i in done:
                    continue
                if rt.STOP:
                    raise SystemExit(75)
                restore(i)
                for e in range(1,DEPTH[i]+1):
                    observed=[]
                    def trace(begin):
                        pair=rate(begin)
                        observed.append(list(pair))
                        return pair
                    with patch.object(decay,'layout',lambda a:layout(a,e)), \
                         patch.object(decay,'rates',trace), \
                         patch.object(decay,'halve_first_moments',keep_moments):
                        meta=decay.train(bundle,i)
                    assert observed==cycles.SCHEDULE
                    meta.pop('split_seed')
                    meta.update(epoch=e,role='cycle_end',retain=1.,cumulative_updates=21*e)
                    evaluate(meta)
                atomic_json(progress,data)
    check(role,j,data)
    atomic_json(d/'complete.json',data)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['plan','stable','branch'])
    ap.add_argument('stage',nargs='?',type=int,choices=range(4))
    args=ap.parse_args()
    cfg=design()
    if args.mode=='plan' and not SPEC.exists():
        assert not STORE.exists()
        atomic_json(SPEC,cfg)
    assert read(SPEC)==cfg
    print('Validated',len(ARMS),'arms and',sum(DEPTH.values()),'cycle snapshots.',cfg['train_flops'])
    if args.mode!='plan':
        assert os.environ['SLURM_JOB_ID']
        for folder in ('boundaries','temporary'):
            (STORE/folder).mkdir(parents=True,exist_ok=True)
        role=args.mode
        j=args.stage if role=='stable' else int(os.environ['SLURM_ARRAY_TASK_ID'])
        d=STORE/f'{role}{j}'
        d.mkdir(exist_ok=True)
        with (d/'run.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (d/'complete.json').exists():
                train(role,j,d)
            _,rows=predictions(role,j)
            atomic_json(ROOT/f'{role}{j}.json',read(d/'complete.json'))
            if role=='branch':
                # Only this task's single-use scratch states. Keep stage boundaries
                # and all original anchor files, predictions and completion records.
                for i in TASKS[j]:
                    if i not in KEEP:
                        state_file(i).unlink(missing_ok=True)
            print('COMPLETE',role,j,len(rows),flush=True)
