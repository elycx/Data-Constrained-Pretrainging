"""U10, same 58 anchors and row permutations, crossed shift and first-moment settings."""
import argparse
import fcntl
import os
from pathlib import Path
import random
import signal
import tempfile
from unittest.mock import patch

from run import (BASE, IDS, OUT, PLAN, SRC, anchor_file, atomic_json,
                 decay, digest, identity, read)
from rebuild import COMPLETE, RECOVERY, preflight, verify_files

ROOT = OUT/'ablation'
SPEC = ROOT/'design.json'
CELLS = {
    'fixed100': dict(shifted=False,retain=1.0),
    'fixed50': dict(shifted=False,retain=.5),
    'shift100': dict(shifted=True,retain=1.0),
    'shift50': dict(shifted=True,retain=.5),
}
TASKS = ['fixed100','fixed50','shift100','stable']
STABLE_IDS = range(IDS.start-1,IDS.stop)
original_layout = decay.layout
original_moments = decay.halve_first_moments


def fixed_layout(i):
    seed = 10_000_000+2*i
    spans = [(a,min(a+decay.L,decay.U)) for a in range(0,decay.U,decay.L)]
    random.Random(seed+1).shuffle(spans)
    return seed,0,spans


def keep_moments(states):
    values = list(states)
    counts = dict(muon=sum('momentum_buffer' in s for s in values),
                  adamw=sum('exp_avg' in s for s in values))
    assert all(counts.values()) and sum(counts.values())==len(values)
    return counts


def design():
    p,manifest = preflight()
    assert verify_files(p,manifest) and RECOVERY.stat().st_size>0
    saved = read(OUT/'cycle/progress.json')
    assert saved['identity']['plan']==digest(PLAN)
    assert len(saved['snapshots'])==58
    for i,s in zip(IDS,saved['snapshots'],strict=True):
        seed,shift,rows=original_layout(i)
        other,zero,fixed=fixed_layout(i)
        assert (s['anchor'],s['split_seed'],s['shuffle_seed'],s['shift'])==(i,seed,seed+1,shift)
        assert s['updates']==21 and s['targets']==decay.U
        assert other==seed and zero==0 and len(fixed)==len(rows)==decay.E
        assert sum(b-a for a,b in fixed)==decay.U
        # The original row indices agree step for step, only boundaries change.
        assert all((max(0,a-shift), b-shift if b<decay.U else b)==row
                   for (a,b),row in zip(fixed,rows,strict=True))
    return dict(original_plan=digest(PLAN),anchors=digest(COMPLETE),reuse='shift50',
                prior_snapshots=digest(OUT/'cycle/progress.json'),prefix_bytes=RECOVERY.stat().st_size,
                cells=CELLS,tasks=TASKS,first=IDS.start,last=IDS.stop-1,
                extra_resume_point=STABLE_IDS.start,independent_shuffle=True,
                costs=dict(additional_training_flops=3*read(PLAN)['decay_flops'],
                           per_recipe=p['actual_flops']),
                sources={name:digest(SRC/name) for name in ('ablation.py','ablation.sh')})


def predictions(label):
    path=OUT/'cycle/progress.json' if label=='shift50' else ROOT/label/'complete.json'
    obj=read(path)
    if label=='shift50':
        assert digest(path)==read(SPEC)['prior_snapshots']
    else:
        assert obj['identity']==dict(design=digest(SPEC),label=label)
    rows=obj['snapshots']
    assert [s['anchor'] for s in rows]==list(STABLE_IDS if label=='stable' else IDS)
    return path.parent,rows


def train(label):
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
    model,opt,compiled,_=bundle
    dest=ROOT/label
    run_id=dict(design=digest(SPEC),label=label)
    stable=label=='stable'
    indexes=list(STABLE_IDS if stable else IDS)
    snaps=[]
    if (dest/'progress.json').exists():
        prior=read(dest/'progress.json')
        assert prior['identity']==run_id
        snaps=prior['snapshots']
        assert [s['anchor'] for s in snaps]==indexes[:len(snaps)]
    rt.trim_pack(dest,snaps)
    print('START',label,len(snaps),torch.cuda.get_device_name(),torch.__version__,flush=True)
    with tempfile.TemporaryDirectory(dir=os.getenv('SLURM_TMPDIR')) as tmp:
        for i in indexes[len(snaps):]:
            if rt.STOP:
                raise SystemExit(75)
            path = RECOVERY if i<IDS.start else anchor_file(i)
            state=torch.load(path,map_location='cpu',weights_only=False)
            assert state['identity']==identity(i,p) and state['updates']==17+i*21
            if stable:
                model.load_state_dict(state['model'])
            else:
                rt.restore(state,model,opt)
            del state
            if stable:
                meta=dict(anchor=i,role='stable')
            else:
                cell=CELLS[label]
                layout=original_layout if cell['shifted'] else fixed_layout
                adjust=original_moments if cell['retain']==.5 else keep_moments
                # Scope the two substitutions to one decay; the frozen trainer remains unchanged.
                with patch.object(decay,'layout',layout),patch.object(decay,'halve_first_moments',adjust):
                    meta=decay.train(bundle,i)
                assert (meta['shift']>0)==cell['shifted'] and meta['updates']==21
                meta.update(role='end',retain=cell['retain'])
            meta.update(job=os.environ['SLURM_JOB_ID'])
            meta.update({s:rt.evaluation(compiled,p['batch'],dest,Path(tmp),s) for s in rt.SPLITS})
            snaps.append(meta)
            atomic_json(dest/'progress.json',dict(identity=run_id,snapshots=snaps))
            print(label,i,len(snaps),'of',len(indexes),'val',meta['val']['nll'],flush=True)
    assert len(snaps)==len(indexes)
    atomic_json(dest/'complete.json',dict(identity=run_id,snapshots=snaps))
    print('COMPLETE',label,len(snaps),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['plan','run'])
    ap.add_argument('index',type=int,choices=range(len(TASKS)),nargs='?')
    args=ap.parse_args()
    obj=design()
    if args.mode=='plan' and not SPEC.exists():
        atomic_json(SPEC,obj)
    assert obj==read(SPEC)
    if args.mode=='plan':
        print('Verified 58 matched permutations, 58 anchors + prefix checkpoint, 4 cells.',obj)
    else:
        assert os.environ['SLURM_JOB_ID']
        name=TASKS[args.index]
        directory=ROOT/name
        directory.mkdir(exist_ok=True)
        with (directory/'run.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (directory/'complete.json').exists():
                train(name)
            predictions(name)
