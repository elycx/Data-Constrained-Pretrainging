"""U10 1e18 D9–D11+ sweep. One stable path per cell, fixed independent shuffle."""
import argparse
import copy
import fcntl
import math
import os
import signal
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from run import BASE, OUT, SRC, ROOT, BULK, DATA, atomic_json, digest, read, decay
from ablation import fixed_layout, keep_moments

DEST=OUT/'tune30'
STORE=BULK.parent/'tune30'
SPEC=DEST/'design.json'
REF=OUT/'suffix/full'
INITIAL=[(10,100,70),(9,90,80),(11,90,80),(10,90,70),
         (10,100,80),(9,100,70),(11,100,70),(10,110,65)]


def key(d,l,w,seed=0):
    return f'd{d}_lr{l:03d}_wd{w:03d}_s{seed}'


def basepath(d):
    return BASE.parents[1]/f'd{d}'/'plan.json'


def cell(d,l,w,seed=0):
    p=read(basepath(d))
    assert p['arch']['depth']==d and 8<=d<=12 and 65<=l<=135 and 50<=w<=110
    assert p['rows_per_epoch']==decay.E and p['batch']==decay.BATCH and p['U']==decay.U
    E=decay.E
    lo,hi=round(.07*p['whole']),round(.24*p['whole'])
    grid=[]
    for k in range(lo,hi+1):
        a=p['whole']-2*k+1
        b=p['whole']-k
        trunk=p['leading']+b*E
        assert b-a+1==k and (trunk+k*E)*p['arch']['row_flops']==p['actual_flops']<=1e18
        grid.append(dict(k=k,first=a,last=b,trunk_epochs=b+p['leading']*decay.L/decay.U,
                         suffix_pct=100*k*E/trunk,flops=p['actual_flops']))
    anchors=sorted({i for r in grid for i in range(r['first'],r['last']+1)})
    assert anchors==list(range(grid[-1]['first'],grid[0]['last']+1))
    return dict(key=key(d,l,w,seed),depth=d,N=p['arch']['N'],lr=l/100,wd=w/100,seed=seed,
                peak_lr_multiplier=p['base_lr_multiplier']*l/100,peak_wd=p['base_wd']*w/100,
                anchors=anchors,arms=grid,stable_to=grid[0]['last'],base=digest(basepath(d)),
                train_flops=(p['leading']+(grid[0]['last']+len(anchors))*E)*p['arch']['row_flops'])


def design():
    sources={f:digest(SRC/f) for f in ('tune30.py','tune30.sh','decay.py','ablation.py','run.py')}
    for d in range(8,13):
        p=read(basepath(d))
        for name,h in p['source_sha256'].items():
            assert digest(ROOT/name)==h,name
        for name,info in p['data'].items():
            assert digest(DATA/f'{name}.bin')==info['sha256']
    assert cell(10,90,80)['arms'][0]['k']<=28<=cell(10,90,80)['arms'][-1]['k']
    assert read(REF/'summary.json')['selected']['L1_joint']['k']==28
    return dict(sources=sources,extra={f:digest(ROOT/'reproduction'/f) for f in
                ('u10_trunk/worker.py','cycle_grid/runtime.py','cim_fine/cim_select.py')},
                budget_gpu_seconds=108000,initial=[cell(*params) for params in INITIAL],
                baseline=digest(REF/'summary.json'),criterion='joint minimum calibration NLL, ties lower K',
                one_cycle=True,shuffle='10000001 + 2 * anchor',retain=1.,shift=0,
                store=str(STORE),plans={str(d):digest(basepath(d)) for d in range(8,13)})


def expected(c,upto):
    return [(i,e) for i in range(1,upto+1) for e in ([0,1] if i in c['anchors'] else [0])]


def verify(c,rows,upto):
    assert [(s['anchor'],s['epoch']) for s in rows]==expected(c,upto)
    for s in rows:
        if s['epoch']:
            assert s['retain']==1 and s['shift']==0 and s['shuffle_seed']==10000001+2*s['anchor']
            assert s['updates']==21 and s['targets']==10_000_000
    for split,count in (('calib',2097152),('val',9998336)):
        off=0
        for s in rows:
            assert s[split]['tokens']==count and s[split]['offset']==off
            off+=s[split]['bytes']
        if off:
            assert (STORE/c['key']/f'{split}.f32.zst').stat().st_size>=off


def train(c,folder,bulk,stamp):
    import torch
    import worker
    from cycle_grid import runtime as rt
    p=read(basepath(c['depth']))
    rt.check_sources(p)
    assert p['torch']==torch.__version__ and c['base']==digest(basepath(c['depth']))
    worker.configure_data()
    signal.signal(signal.SIGTERM,rt.request_stop)
    spec=dict(seed=c['seed'],depth=c['depth'],N=c['N'],wd=p['base_wd'],
              lr_multiplier=p['base_lr_multiplier'],transfer_epochs=p['transfer_epochs'])
    bundle=rt.build(spec,p['batch'])
    model,opt,compiled,loader=bundle
    assert len(loader.tokens)==decay.U
    group=dict(lr=c['lr'],wd=c['wd'])
    snaps=[]
    done=-1
    if rt.restart_pointer(bulk):
        state=rt.saved_state(bulk)
        assert state['identity']==stamp
        done=state['completed']
        snaps=state['snapshots']
        rt.restore(state,model,opt)
        del state
    verify(c,snaps,done)
    rt.trim_pack(bulk,snaps)
    print('START',c['key'],done,c['stable_to'],len(c['anchors']),torch.cuda.get_device_name(),torch.__version__)
    lastsave=time.monotonic()
    job=os.environ['SLURM_JOB_ID']
    with tempfile.TemporaryDirectory(dir=os.getenv('SLURM_TMPDIR')) as tmp:
        def evaluate(meta):
            meta.update(job=job)
            meta.update({s:rt.evaluation(compiled,p['batch'],bulk,Path(tmp),s) for s in rt.SPLITS})
            model.train()
            snaps.append(meta)
        for i in range(done+1,c['stable_to']+1):
            if rt.STOP:
                raise SystemExit(75)
            start=0 if i==0 else p['leading']+(i-1)*decay.E
            end=p['leading']+i*decay.E
            steps=0 if i==0 else math.ceil(p['leading']/240)+(i-1)*21
            loss=worker.segment(bundle,start,end,group,steps)
            assert math.isfinite(loss)
            if i:
                evaluate(dict(anchor=i,epoch=0,role='stable',train_nll=loss))
            if i in c['anchors']:
                # Independent copy of both mutable state dicts on this GPU, restored
                # before advancing the main trajectory or committing a checkpoint.
                state=dict(model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),
                           torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
                with patch.object(decay,'layout',fixed_layout),patch.object(decay,'halve_first_moments',keep_moments), \
                     patch.object(decay,'LR',c['lr']),patch.object(decay,'WD',c['wd']):
                    meta=decay.train(bundle,i)
                    assert abs(decay.rates(0)[0]-c['lr'])<1e-10 and decay.rates(decay.E-1)[1]==c['wd']
                meta.update(epoch=1,role='end',retain=1.)
                evaluate(meta)
                model.load_state_dict(state['model'])
                opt.load_state_dict(state['optimizer'])
                torch.set_rng_state(state['torch_rng'])
                torch.cuda.set_rng_state_all(state['cuda_rng'])
                del state
            if time.monotonic()-lastsave>=480 or i==c['stable_to']:
                rt.save_state(bulk,model,opt,stamp,i,end,snaps)
                lastsave=time.monotonic()
            print('PROGRESS',c['key'],i,c['stable_to'],len(snaps),'calib',snaps[-1]['calib']['nll'] if i else None)
    verify(c,snaps,c['stable_to'])
    atomic_json(folder/'complete.json',dict(identity=stamp,snapshots=snaps))


def score(c,folder,bulk,stamp):
    import numpy as np
    import torch
    from cycle_grid import runtime as rt
    from cim_fine.cim_select import Fits
    done=read(folder/'complete.json')
    assert done['identity']==stamp
    rows=done['snapshots']
    verify(c,rows,c['stable_to'])
    ids=[f"A{s['anchor']}-C{s['epoch']}" for s in rows]
    matrix=np.stack([rt.read_snapshot(bulk,'calib',s) for s in rows])
    fits=Fits(matrix,ids,folder/'fits')
    assert fits.backend=='cuda'
    del matrix
    results=[]
    w=np.zeros((len(c['arms']),len(rows)))
    active=np.array([s['epoch'] for s in rows],bool)
    for j,r in enumerate(c['arms']):
        sub=[t for t,s in enumerate(rows) if s['anchor']<=r['last'] and (not s['epoch'] or s['anchor']>=r['first'])]
        assert len(sub)==r['last']+r['k'] and active[sub].sum()==r['k']
        sol=fits.fit(sub)
        assert sol['ids']==[ids[t] for t in sub] and sol['gap']<=1e-7
        w[j,sub]=sol['weights']
        assert w[j].min()>=0 and abs(w[j].sum()-1)<1e-9
        results.append(dict(r,calibration_nll=sol['loss'],gap=sol['gap'],active=int((w[j]>1e-10).sum()),
                            stable_mass=float(w[j,~active].sum())))
        print('CALIB',c['key'],r['k'],sol['loss'])
    del fits
    torch.cuda.empty_cache()
    best=min(range(len(results)),key=lambda j:(results[j]['calibration_nll'],results[j]['k']))
    atomic_json(folder/'selection.json',dict(identity=stamp,rows=results,choice=best,ids=ids,weights=w.tolist()))
    vals=torch.empty((len(rows),9998336),device='cuda',dtype=torch.float64)
    for i,s in enumerate(rows):
        v=rt.read_snapshot(bulk,'val',s)
        assert abs(-v.mean(dtype=np.float64)-s['val']['nll'])<1e-9
        vals[i].copy_(torch.from_numpy(v))
        vals[i].exp_()
    weights=torch.from_numpy(w).cuda()
    seq=torch.empty((len(results),4882),device='cuda',dtype=torch.float64)
    for a in range(0,4882,64):
        b=min(4882,a+64)
        seq[:,a:b]=-(weights@vals[:,a*2048:b*2048]).log_().reshape(len(results),-1,2048).mean(dim=2)
    seq=seq.cpu().numpy()
    assert np.isfinite(seq).all()
    for j,r in enumerate(results):
        r['validation_nll']=float(seq[j].mean())
        r['weighted_member_nll']=float(w[j]@np.array([s['val']['nll'] for s in rows]))
        r['gain']=r['weighted_member_nll']-r['validation_nll']
    atomic_json(folder/'best_rows.json',seq[best].tolist())
    atomic_json(folder/'result.json',dict(identity=stamp,selected=results[best],results=results,job=os.environ['SLURM_JOB_ID']))
    print('SELECTED',c['key'],results[best])


def run(c):
    assert os.environ['SLURM_JOB_ID']
    folder=DEST/c['key']
    bulk=STORE/c['key']
    folder.mkdir(parents=True,exist_ok=True)
    bulk.mkdir(exist_ok=True,parents=True)
    with (folder/'lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stamp=dict(design=digest(SPEC),cell=c)
        if not (folder/'config.json').exists():
            atomic_json(folder/'config.json',stamp)
        assert read(folder/'config.json')==stamp
        if not (folder/'complete.json').exists():
            train(c,folder,bulk,stamp)
        if not (folder/'result.json').exists():
            import gc,torch
            gc.collect()
            torch.cuda.empty_cache()
            score(c,folder,bulk,stamp)
        assert read(folder/'result.json')['identity']==stamp
        # Clear only transient restart slots created by this trial after scoring.
        for slot in (0,1):
            (bulk/'work'/f'restart_{slot}.pt').unlink(missing_ok=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['plan','initial','trial'])
    ap.add_argument('params',type=int,nargs='*')
    args=ap.parse_args()
    obj=design()
    if args.mode=='plan' and not SPEC.exists():
        assert not STORE.exists()
        atomic_json(SPEC,obj)
    assert obj==read(SPEC)
    if args.mode=='plan':
        for c in obj['initial']:
            print(c['key'],c['N'],c['arms'][0]['k'],c['arms'][-1]['k'],c['stable_to'],len(c['anchors']),c['train_flops'])
    elif args.mode=='initial':
        run(obj['initial'][int(os.environ['SLURM_ARRAY_TASK_ID'])])
    else:
        run(cell(*args.params))
