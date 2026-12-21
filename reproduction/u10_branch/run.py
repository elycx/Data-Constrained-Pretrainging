"""Paired decay comparison at fixed K. The default entry only consumes saved states."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import tempfile

import decay
from cim_common import atomic_json, digest, ROOT

SRC = Path(__file__).resolve().parent
OUT = ROOT/'reproduction/outputs/u10_branch'
BASE = ROOT/'reproduction/outputs/u10_trunk_scaling_law/c10/d10/plan.json'
DATA = ROOT/'reproduction/outputs/data'
GRID = ROOT/'reproduction/outputs/paper_u10_c1e18/diagnostics/grid_best.csv'
BULK = Path('/cfs/homes/xcyle/project_artifacts/u10_branch/d10_lr090_wd080_s0')
ANCHORS = BULK/'anchors'
GROUP = dict(lr=decay.LR, wd=decay.WD)
IDS = range(decay.FIRST, decay.LAST+1)
PLAN = OUT/'plan.json'


def read(path):
    return json.loads(path.read_text())


def anchor_file(i):
    return ANCHORS/f'anchor_{i:03d}.pt'


def configuration():
    p = read(BASE)
    with GRID.open() as f:
        ref = min(csv.DictReader(f),key=lambda row:float(row['calibration_nll']))
    assert ref['id']=='lr090_wd080' and int(ref['k'])==len(IDS)
    assert (float(ref['lr']),float(ref['wd']))==(decay.LR,decay.WD)
    assert (p['arch']['depth'],p['seed'],p['U'],p['rows_per_epoch'],p['batch'])==(10,0,decay.U,decay.E,decay.BATCH)
    arm = p['arms'][len(IDS)-1]
    assert (arm['first'],arm['last'],arm['k'])==(IDS.start, IDS.stop-1, len(IDS))
    assert arm['trunk_rows']+len(IDS)*decay.E==p['rows']
    for name,h in p['source_sha256'].items():
        assert digest(ROOT/name)==h,name
    for key,v in p['data'].items():
        assert digest(DATA/f'{key}.bin')==v['sha256']
    return dict(base=digest(BASE), group=GROUP, arm=arm, seed=p['seed'],
                stable_flops=arm['trunk_rows']*p['arch']['row_flops'],
                decay_flops=len(IDS)*decay.E*p['arch']['row_flops'],
                reference=ref, momentum=dict(momentum_buffer=.5,exp_avg=.5,second_moments=1),
                branches=[dict(anchor=i,split_seed=seed,shuffle_seed=seed+1,shift=shift)
                          for i in IDS for seed,shift,_ in [decay.layout(i)]],
                sources={n:digest(SRC/n) for n in ['run.py','run.sh','decay.py']})


def missing():
    return [i for i in IDS if not anchor_file(i).is_file() or anchor_file(i).stat().st_size==0]


def identity(i,p):
    return dict(base=digest(BASE),group=GROUP,seed=p['seed'],anchor=i,
                row=p['leading']+i*decay.E)


def branches(p):
    if missing():
        raise FileNotFoundError(f'Missing stable anchors {missing()}. No training started.')
    import torch
    import worker
    from cycle_grid import runtime as rt
    from cycle30_search.macro_worker import score
    rt.check_sources(p)
    assert torch.__version__==p['torch']
    worker.configure_data()
    signal.signal(signal.SIGTERM,rt.request_stop)
    spec=dict(seed=p['seed'],depth=p['arch']['depth'],N=p['arch']['N'],
              wd=p['base_wd'],lr_multiplier=p['base_lr_multiplier'],transfer_epochs=p['transfer_epochs'])
    bundle=rt.build(spec,p['batch'])
    model,opt,compiled,_=bundle
    dest=OUT/'cycle'
    dest.mkdir(exist_ok=True)
    run_id=dict(plan=digest(PLAN))
    snaps=[]
    if (dest/'progress.json').exists():
        done=read(dest/'progress.json')
        assert done['identity']==run_id
        snaps=done['snapshots']
        assert [s['anchor'] for s in snaps]==list(IDS)[:len(snaps)]
    rt.trim_pack(dest,snaps)
    with tempfile.TemporaryDirectory(dir=os.getenv('SLURM_TMPDIR')) as tmp:
        for i in list(IDS)[len(snaps):]:
            if rt.STOP:
                raise SystemExit(75)
            state=torch.load(anchor_file(i),map_location='cpu',weights_only=False)
            assert state['identity']==identity(i,p)
            rt.restore(state,model,opt)
            del state
            meta=decay.train(bundle,i)
            meta.update(role='end',trained_epochs=(p['leading']/decay.E)+i+1,job=os.environ['SLURM_JOB_ID'])
            meta.update({s:rt.evaluation(compiled,decay.BATCH,dest,Path(tmp),s) for s in rt.SPLITS})
            snaps.append(meta)
            atomic_json(dest/'progress.json',dict(identity=run_id,snapshots=snaps))
            print('DECAY',i,len(snaps),'val',meta['val']['nll'],flush=True)
    assert len(snaps)==len(IDS)
    fitted=score(snaps,dest,'k58',p['rows']/decay.E,run_id)
    ref=read(PLAN)['reference']
    comparison=dict(identity=run_id,score=fitted,reference=ref,
                    gain_nats=float(ref['validation_nll'])-fitted['validation_nll'],
                    calibration_gain=float(ref['calibration_nll'])-fitted['calibration_nll'])
    atomic_json(OUT/'comparison.json',comparison)
    print('DONE',fitted['validation_nll'],'gain',comparison['gain_nats'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['plan','check','branches'])
    mode=parser.parse_args().command
    cfg=configuration()
    if mode=='plan' and not PLAN.exists():
        atomic_json(PLAN,cfg)
    assert read(PLAN)==cfg
    print('K',len(IDS),'stable FLOPs',cfg['stable_flops'],'decay FLOPs',cfg['decay_flops'],
          'missing anchors',len(missing()),flush=True)
    if mode=='check' and missing():
        raise SystemExit('Branch-only training blocked: missing stable weights and optimizer states.')
    if mode=='branches':
        assert os.environ['SLURM_JOB_ID']
        with (OUT/'branches.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (OUT/'comparison.json').exists():
                branches(read(BASE))
