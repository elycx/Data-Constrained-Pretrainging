"""Original-paper selection and an equal-training-compute independent-trajectory comparison."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from independent_u20 import BASE,DATA,OLD_RUNS,U,N,SPE,hp
from run import UPSTREAM,PIN

ARMS={'single64_s0':[(OLD_RUNS,0)],
      'single64_s1':[(BASE/'r64_s1/runs.csv',1)],
      'ensemble64_m2':[(OLD_RUNS,0),(BASE/'r64_s1/runs.csv',1)],
      'single128_s0':[(BASE/'r128_s0/runs.csv',0)]}

def inputs_for(arm):
    rows=[]
    for slot,(path,actual_seed) in enumerate(ARMS[arm]):
        source=list(csv.DictReader(path.open()));assert len(source)==1
        row=source[0];assert int(row['seed'])==actual_seed
        folder=Path(row['path']);info=json.loads((folder/'args.json').read_text())
        r=128 if arm=='single128_s0' else 64
        assert info['U']==20 and info['d']==11 and info['N']==N and info['R']==r and info['seed']==actual_seed
        assert (info['elr'],info['wd'])==hp(r) and info['device_batch_size']==40 and info['grad_accum_steps']==6
        assert [s['step'] for s in info['snapshots']]==list(range((r//2+1)*SPE,(r+1)*SPE,SPE))
        for split in ('val','calib'):
            assert (folder/f'{split}_nll.f16').stat().st_size==r//2*info[f'{split}_tokens']*2
        row={**row,'seed':str(slot)}
        rows.append((row,info,actual_seed))
    return rows

def score_arm(arm):
    items=inputs_for(arm);folder=BASE/'scores'/arm;folder.mkdir(parents=True,exist_ok=True)
    r=items[0][1]['R'];m=len(items);e,w=hp(r)
    csvpath=folder/'input_runs.csv'
    with csvpath.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['U','d','R','seed','eLR','WD','path']);writer.writeheader();writer.writerows([row for row,_,_ in items])
    original=(UPSTREAM/'score.py').read_text()
    source=original.replace('np.float32','np.float64')
    insertion='''loss = val_loss(rows, w)
# Record the already selected rows and weights without changing selection.
with open(os.environ["SELECTION_DETAILS_PATH"], "w") as detail_file:
    json.dump(dict(strategy=strategy, calibration_nll=float(calib_loss), validation_nll=float(loss),
                   rows=rows.tolist(), weights=(w/w.sum()).tolist(),
                   snapshots_per_run=[len(x) for x in calib]), detail_file, indent=2)
'''
    old='loss = val_loss(rows, w)';assert source.count(old)==1;source=source.replace(old,insertion)
    script=folder/'score_float64.py';script.write_text(source)
    metadata=dict(arm=arm,R=r,M=m,actual_seeds=[actual for _,_,actual in items],
                  source_runs=[dict(path=row['path'],actual_seed=actual,
                      args_sha256=hashlib.sha256((Path(row['path'])/'args.json').read_bytes()).hexdigest()) for row,_,actual in items],
                  upstream_commit=PIN,original_score_sha256=hashlib.sha256(original.encode()).hexdigest(),
                  executed_score_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  adaptation='float64 probabilities and passive selected-row/weight recording; selection/shortlist/EM unchanged')
    (folder/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    cmd=[sys.executable,str(script),'-U','20','-d','11','-R',str(r),'-M',str(m),'-elr',str(e),'-wd',str(w),
         '--runs-csv',str(csvpath),'--scores-csv',str(folder/'scores.csv')]
    print(' '.join(cmd),flush=True)
    subprocess.run(cmd,check=True,env={**os.environ,'SELECTION_DETAILS_PATH':str(folder/'selection.json')})

def audit_arm(arm):
    import numpy as np
    folder=BASE/'scores'/arm;selection=json.loads((folder/'selection.json').read_text());items=inputs_for(arm)
    catalog=[]
    for slot,(row,info,actual_seed) in enumerate(items):
        arrays={s:np.memmap(Path(row['path'])/f'{s}_nll.f16',dtype=np.float16,mode='r',
                          shape=(len(info['snapshots']),info[f'{s}_tokens'])) for s in ('val','calib')}
        assert all(np.isfinite(a).all() for a in arrays.values())
        for j,snap in enumerate(info['snapshots']):
            catalog.append(dict(slot=slot,actual_seed=actual_seed,epoch=snap['step']//SPE,
                                arrays={s:a[j] for s,a in arrays.items()}))
    weights=selection['weights'];selected=[catalog[i] for i in selection['rows']]
    assert len(weights)==len(selected) and abs(sum(weights)-1)<1e-12 and all(w>=0 for w in weights)
    audited={}
    for split in ('calib','val'):
        n=len(selected[0]['arrays'][split]);total=0.
        for start in range(0,n,262144):
            mixture=np.full(min(262144,n-start),-np.inf,dtype=np.float64)
            for candidate,w in zip(selected,weights):
                if w>0:mixture=np.logaddexp(mixture,np.log(w)-candidate['arrays'][split][start:start+262144].astype(np.float64))
            total-=float(np.maximum(mixture,np.log(1e-30)).sum())
        audited[split]=total/n
    assert abs(audited['val']-selection['validation_nll'])<1e-9
    assert abs(audited['calib']-selection['calibration_nll'])<1e-9
    masses={str(seed):sum(w for candidate,w in zip(selected,weights) if candidate['actual_seed']==seed) for _,_,seed in items}
    return dict(arm=arm,R=items[0][1]['R'],M=len(items),actual_seeds=[seed for _,_,seed in items],
                total_model_epochs=items[0][1]['R']*len(items),
                strategy=selection['strategy'],selected_snapshots=len(selected),
                validation_nll=audited['val'],calibration_nll=audited['calib'],trajectory_weight_mass=masses,
                selected=[dict(actual_seed=c['actual_seed'],epoch=c['epoch'],weight=w) for c,w in zip(selected,weights)])

def report():
    import math
    plan=json.loads((BASE/'plan.json').read_text())
    rows=[audit_arm(arm) for arm in ARMS]
    long=next(r for r in rows if r['arm']=='single128_s0')
    ensemble=next(r for r in rows if r['arm']=='ensemble64_m2')
    assert long['total_model_epochs']==ensemble['total_model_epochs']==128
    assert ensemble['actual_seeds']==[0,1]
    gain=long['validation_nll']-ensemble['validation_nll']
    summary=dict(plan=plan,arms=rows,primary_gain_nats=gain,
                 primary_ppl_reduction_percent=100*(1-math.exp(-gain)),
                 both_independent_trajectories_contribute=all(w>1e-6 for w in ensemble['trajectory_weight_mass'].values()),
                 observed_M2_better_at_equal_training_compute=gain>0,
                 interpretation_limit='A small fixed-N pilot with one 128-epoch baseline seed; not a global compute-optimality proof or seed-variance estimate')
    (BASE/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    columns=['arm','R','M','total_model_epochs','strategy','selected_snapshots','validation_nll','calibration_nll']
    with (BASE/'comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows([{k:r[k] for k in columns} for r in rows])
    with (BASE/'selected_snapshot_weights.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['arm','actual_seed','epoch','weight']);writer.writeheader()
        for row in rows:
            writer.writerows([dict(arm=row['arm'],**c) for c in row['selected']])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.8))
    labels=['1 x 64 (seed 0)','1 x 64 (seed 1)','2 x 64 (independent)','1 x 128 (seed 0)']
    values=[r['validation_nll'] for r in rows]
    bars=ax.bar(labels,values,color=['gray','silver','tab:blue','tab:orange'])
    low=min(values);high=max(values);pad=max(.015,(high-low)*.5)
    ax.set_ylim(low-pad,high+pad);ax.set_ylabel('Validation NLL (nats; lower is better)')
    ax.set_title('U=20M, N=100.8M: original-paper snapshot selection')
    for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+.001,f'{value:.6f}',ha='center',fontsize=9)
    ax.tick_params(axis='x',labelsize=9);ax.grid(axis='y',alpha=.2)
    fig.text(.5,.015,'First two arms cost 64 model-epochs each; last two cost 128 each. Weights and subsets selected only on calibration.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.04,1,1));fig.savefig(BASE/'comparison.png',dpi=180);fig.savefig(BASE/'comparison.pdf')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('plan','arms')},indent=2))
    for row in rows:print(row['arm'],row['validation_nll'],row['strategy'],row['trajectory_weight_mass'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['short','long','report']);a=p.parse_args()
    if a.stage=='short':
        for arm in ['single64_s0','single64_s1','ensemble64_m2']:score_arm(arm)
    elif a.stage=='long':score_arm('single128_s0')
    else:report()
