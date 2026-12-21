import hashlib
import json
import math
from pathlib import Path

import numpy as np

from cim_common import atomic_json
from cim_select import mixture_audit
from scipy.optimize import minimize

OUT = Path(__file__).resolve().parent
GREEDY = OUT.parent / 'm1'
RUN = OUT.parent.parent / 'm1-s0/complete.json'
BUDGET = 4_800_000_000
QUARTERS = [(0,41),(41,82),(82,123),(123,164)]


def read(path):
    return json.loads(path.read_text())


def describe(method, indices, weights, calibration_nll, validation_nll):
    assert len(indices)==len(weights) and math.isclose(math.fsum(weights),1.,abs_tol=1e-10)
    members = [(int(i),float(w)) for i,w in zip(indices,weights,strict=True) if w>1e-9]
    quarters=[]
    for start,end in QUARTERS:
        chunk=[w for i,w in members if start<=i<end]
        quarters.append(dict(first_cycle=start+1,last_cycle=end,count=len(chunk),weight=math.fsum(chunk)))
    return dict(method=method,k=len(members),quarters=quarters,calibration_nll=calibration_nll,
                validation_nll=validation_nll,members=[dict(cycle=i+1,weight=w) for i,w in members])


def fit_probabilities(probabilities, initial=None, tolerance=1e-11, gap_tolerance=2e-5):
    size, tokens = probabilities.shape
    initial = np.full(size,1/size) if initial is None else initial

    def objective(weights):
        q = weights @ probabilities
        assert np.all(q>0)
        return -np.log(q).mean(), -(probabilities @ np.reciprocal(q))/tokens

    optimum = minimize(objective, initial, jac=True, method='SLSQP',
                       bounds=[(0.,1.)]*size,
                       constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones(size))],
                       options=dict(ftol=tolerance,maxiter=1500))
    weights = np.maximum(optimum.x,0.)
    weights /= weights.sum()
    loss, gradient = objective(weights)
    gap = max(0.,float(-gradient.min()-1.))
    assert optimum.success and gap < gap_tolerance, (optimum.message, gap)
    return weights, float(loss), gap, optimum.nit


def main():
    snapshots=read(RUN)['snapshots']
    assert len(snapshots)==164
    old=read(GREEDY/'scores.json')
    assert hashlib.sha256(RUN.read_bytes()).hexdigest()==old['manifest']['training_sha256'][0]
    original,=(r for r in old['scores'] if r['inference_budget']==BUDGET)
    count=original['k']
    assert count==30
    ids=[f'm1-s0:c{i}' for i in range(1,len(snapshots)+1)]
    original_indices=[int(m['id'].split(':c')[1])-1 for m in original['members']]
    summaries=[describe('original_forward_greedy',original_indices,[m['weight'] for m in original['members']],
                         original['calibration_nll'],original['validation_nll'])]
    probabilities=np.empty((len(ids),snapshots[0]['calib']['tokens']),dtype=np.float64)
    for i,s in enumerate(snapshots):
        record=s['calib']
        source=Path(record['path'])
        assert source.stat().st_size==4*record['tokens'] and record['tokens']==probabilities.shape[1]
        logp=np.memmap(source,dtype=np.float32,mode='r')
        assert abs(-logp.mean(dtype=np.float64)-record['nll'])<1e-9
        np.exp(logp,out=probabilities[i],dtype=np.float64)
    sample_indices=np.sort(np.random.default_rng(0).choice(probabilities.shape[1],size=262144,replace=False))
    print('FITTING_WARM_START',len(ids),len(sample_indices),flush=True)
    warm,_,_,_=fit_probabilities(np.ascontiguousarray(probabilities[:,sample_indices]),tolerance=1e-9,
                                 gap_tolerance=5e-4)
    print('FITTING_ALL',len(ids),probabilities.shape[1],flush=True)
    dense_weights,loss,gap,iters=fit_probabilities(probabilities,initial=warm)
    assert loss<=original['calibration_nll']+1e-9
    summaries.append(dict(describe('joint_fit_all_candidates',list(range(len(ids))),dense_weights,loss,None),
                          optimality_gap=gap,iterations=iters))
    print('DENSE_COMPLETE',[(q['count'],q['weight']) for q in summaries[-1]['quarters']],flush=True)
    atomic_json(OUT/'partial.json',dict(inference_budget=BUDGET,summaries=summaries))
    order=np.argsort(-dense_weights,kind='stable')
    balanced=[]
    for (start,stop), quota in zip(QUARTERS,(8,7,7,8),strict=True):
        balanced.extend([int(i) for i in order if start<=i<stop][:quota])
    # Rank by the one joint solution, or require approximately equal counts per quarter.
    for name,support in [('joint_fit_top_30',order[:count].tolist()),('joint_fit_time_balanced_30',balanced)]:
        print('REFIT',name,len(support),flush=True)
        support.sort()
        initial=dense_weights[support].copy()
        initial/=initial.sum()
        weights,loss,gap,iters=fit_probabilities(probabilities[support],initial=initial)
        val=mixture_audit(snapshots,support,weights,'val')['nll']
        summaries.append(dict(describe(name,support,weights,loss,val),optimality_gap=gap,iterations=iters))
    atomic_json(OUT/'summary.json',dict(inference_budget=BUDGET,summaries=summaries))
    print('COMPLETE_SELECTION_CHECK',[(r['method'],r['k'],r['validation_nll']) for r in summaries],flush=True)


if __name__=='__main__':
    main()
