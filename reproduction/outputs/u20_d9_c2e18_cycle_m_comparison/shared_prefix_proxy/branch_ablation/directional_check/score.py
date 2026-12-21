"""CPU directional greedy ablation, with the original full proxy as a matched control."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from cycle_budget_d9_proxy_ablation import ARMS, EXPERIMENT, PROXY, TRAINING_PLAN, atomic_json, digest, pool, read_json
from cim_select import mixture_audit

OUT=Path(__file__).resolve().parent
BASELINES=('m1','m2')


def full_pool():
    data,_,proxy=pool('long_only')
    short=proxy['branches'][1]
    archived=read_json(TRAINING_PLAN)['cases'][1]['trajectories'][0]
    source=Path(archived['archived_manifest'])
    assert digest(source)==short['manifest_sha256']
    stored=read_json(source)
    for s in stored['snapshots']:
        if s['row']<=short['cutoff_row']:
            data.append(dict(s,id=f"{short['label']}:c{len(data)-proxy['branches'][0]['snapshots']+1}",branch='short'))
    assert len(data)==sum(b['snapshots'] for b in proxy['branches'])
    return data,proxy['virtual_train_flops'],proxy


def baseline_pool(which):
    m=int(which[-1])
    plan=read_json(TRAINING_PLAN)
    proxy=read_json(PROXY/'plan.json')
    previous=read_json(EXPERIMENT/'weighted_greedy'/which/'scores.json')
    case=plan['cases'][m-1]
    assert case['M']==m
    data=[]
    compute=0
    for t,sha in zip(case['trajectories'],previous['manifest']['training_sha256'],strict=True):
        folder=EXPERIMENT/t['label']
        source=Path(t.get('archived_manifest',folder/'complete.json'))
        assert digest(source)==sha
        stored=read_json(source)
        spec=t['spec']
        assert stored['identity']['spec']==spec and len(stored['snapshots'])==spec['complete_cycles']
        data.extend(dict(s,id=f"{t['label']}:c{i}",branch=t['label'])
                    for i,s in enumerate(stored['snapshots'],1))
        compute+=spec['actual_train_flops']
    assert compute==proxy['virtual_train_flops']==previous['scores'][0]['train_flops']
    return data,compute,proxy


def scores(which):
    if which=='full_proxy':
        snaps,cost,proxy=full_pool()
    elif which in BASELINES:
        snaps,cost,proxy=baseline_pool(which)
    else:
        snaps,cost,proxy=pool(which)
    dest=OUT/which
    dest.mkdir(exist_ok=True)
    tokens=snaps[0]['calib']['tokens']
    p=np.empty((len(snaps),tokens),dtype=np.float64)
    singles=np.empty(len(snaps))
    for i,s in enumerate(snaps):
        record=s['calib']
        raw=Path(record['path']).read_bytes()
        assert record['tokens']==tokens and len(raw)==tokens*4 and hashlib.sha256(raw).hexdigest()==record['sha256']
        logp=np.frombuffer(raw,dtype=np.float32)
        singles[i]=-logp.mean(dtype=np.float64)
        assert abs(singles[i]-record['nll'])<1e-9
        np.exp(logp,out=p[i],dtype=np.float64)
    caps={I:I//proxy['decode_flops'] for I in proxy['inference_budgets']}
    subset=[int(singles.argmin())]
    w=np.ones(1)
    q=p[subset[0]]
    loss=float(singles[subset[0]])
    gap=0.0
    path=[]
    for k in range(1,max(caps.values())+1):
        if k>1:
            direction=(p@np.reciprocal(q))/tokens
            direction[subset]=-np.inf
            subset.append(int(direction.argmax()))
            chosen=p[subset]

            def objective(weights):
                mix=weights@chosen
                return -np.log(mix).mean(), -(chosen@np.reciprocal(mix))/tokens

            result=minimize(objective,np.r_[w*(1-1/k),1/k],jac=True,method='SLSQP',bounds=[(0.,1.)]*k,
                            constraints=dict(type='eq',fun=lambda v:v.sum()-1,jac=lambda v:np.ones(k)),
                            options=dict(ftol=1e-12,maxiter=500))
            w=np.maximum(result.x,0.)
            w/=w.sum()
            loss_new,gradient=objective(w)
            gap=max(0.,float(-gradient.min()-1.))
            assert result.success and gap<2e-5 and loss_new<=loss+1e-8,(k,result.message,gap,loss,loss_new)
            q=w@chosen
            loss=float(loss_new)
        path.append(dict(subset=subset.copy(),weights=w.tolist(),loss=loss,optimality_gap=gap))
        if k in caps.values():
            print('FITTED',which,k,loss,flush=True)
    atomic_json(dest/'greedy_path.json',dict(selection='All-candidate directional forward greedy, with joint simplex fitting',path=path))
    del p,q,chosen
    all_rows=[]
    for I,k in caps.items():
        item=path[k-1]
        support,w=zip(*[(i,w) for i,w in zip(item['subset'],item['weights'],strict=True) if w>1e-12],strict=True)
        audit={split:mixture_audit(snaps,support,w,split) for split in ('calib','val')}
        assert abs(item['loss']-audit['calib']['nll'])<1e-9
        all_rows.append(dict(I=I,k=len(w),train_flops=cost,candidates=len(snaps),validation_nll=audit['val']['nll'],
                             calibration_nll=audit['calib']['nll'],audit=audit,
                             members=[dict(id=snaps[i]['id'],branch=snaps[i]['branch'],weight=v)
                                      for i,v in zip(support,w,strict=True)]))
        print('SCORE',which,I,len(w),audit['val']['nll'],flush=True)
    atomic_json(dest/'scores.json',dict(scores=all_rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=(*ARMS,'full_proxy',*BASELINES))
    scores(parser.parse_args().arm)
