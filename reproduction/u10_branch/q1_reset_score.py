"""Calibrate the two consecutive stages jointly, then compare on paired text."""
import gc
import os

import numpy as np
import torch

from audit import interval
from cim_fine.cim_select import Fits
from cycle_grid import runtime as rt
from q1_joint import atomic_json, read


def compare(out, pair, full, cfg, stages):
    items = [(path, s) for path, seq in stages for s in seq]
    n = len(stages[0][1])
    assert n == 113 and len(items) == 216
    labels = [f"{p.name}-{s['anchor']}-{s['calib']['sha256']}" for p,s in items]
    assert len(set(labels)) == len(items)
    x = np.stack([rt.read_snapshot(p, 'calib', s) for p,s in items])
    assert x.shape == (216,2097152)
    fits = Fits(x,labels,out/'fits')
    assert fits.backend == 'cuda'
    sets = {'joint': list(range(len(items))), 'first': list(range(n)),
            'second': list(range(n,len(items)))}
    solutions = {k: fits.fit(ids) for k,ids in sets.items()}
    weights = np.zeros((3,len(items)))
    for j,(k,sol) in enumerate(solutions.items()):
        assert sol['subset'] == sets[k] and sol['gap'] <= 1e-7
        weights[j,sets[k]] = sol['weights']
        assert weights[j].min() >= 0 and abs(weights[j].sum()-1) < 1e-9
    assert solutions['joint']['loss'] <= min(solutions[k]['loss'] for k in ('first','second')) + 1e-7
    atomic_json(out/'selection.json',solutions)
    del fits, x
    gc.collect()
    torch.cuda.empty_cache()
    mix = torch.zeros((3,9998336),device='cuda',dtype=torch.float64)
    for i,(p,s) in enumerate(items):
        if not weights[:,i].any():
            continue
        values = rt.read_snapshot(p,'val',s)
        assert abs(values.mean(dtype=np.float64)+s['val']['nll']) < 1e-9
        prob = torch.as_tensor(values,device='cuda',dtype=torch.float64).exp_()
        for j,w in enumerate(weights[:,i]):
            if w > 0:
                mix[j].add_(prob,alpha=float(w))
    rows = -mix.log().view(3,4882,2048).mean(2).cpu().numpy()
    assert np.isfinite(rows).all()
    result = dict(job=os.environ['SLURM_JOB_ID'],flops=cfg['total_flops'],updates=cfg['updates'])
    for j,(k,sol) in enumerate(solutions.items()):
        atomic_json(out/('rows.json' if not j else k+'_rows.json'),rows[j].tolist())
        result[k] = dict(cal=sol['loss'],val=float(rows[j].mean()),gap=sol['gap'],
                         active=int((weights[j]>1e-10).sum()),candidates=len(sets[k]))
    result['joint']['mass'] = [float(w.sum()) for w in (weights[0,:n],weights[0,n:])]
    result['joint']['active_by_stage'] = [int((w>1e-10).sum()) for w in (weights[0,:n],weights[0,n:])]
    for key,base,expected,cal in [('independent',pair,cfg['pair']['joint']['val'],cfg['pair']['joint']['cal']),
                                  ('long',full,cfg['pair']['baseline'],cfg['pair']['baseline_cal'])]:
        ref = np.asarray(read(base/'rows.json'))
        assert ref.shape == (4882,) and abs(ref.mean()-expected)<1e-10
        diff = rows[0]-ref
        result[key] = dict(val=expected,cal=cal,new_minus_ref=float(diff.mean()),
                           ci95=interval(diff,32),ppl_change_pct=float(100*np.expm1(diff.mean())))
    result['final_single_val'] = {p.name:seq[-1]['val']['nll'] for p,seq in stages}
    for key,path in [('seed0',pair/'seed0'),('seed1',pair/'seed1'),('long',full)]:
        result['final_single_val'][key] = read(path/'complete.json')['snapshots'][-1]['val']['nll']
    atomic_json(out/'comparison.json',result)
    print('VERIFIED',result)
