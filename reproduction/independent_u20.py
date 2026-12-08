"""Pre-specified independent M=2 vs M=1 pilot, U=20M, d=11, equal budget 128 epochs."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from run import OUT,UPSTREAM,PIN,preflight

BASE=OUT/'independent_u20'
DATA=OUT/'u20_n100_b64/data'
OLD_RUNS=OUT/'u20_n100_b64/k64/single/runs.csv'
U=20_000_000;D=11;N=49152*D**3+3219456*D;SPE=U//491520
CASES={'r64_s1':dict(R=64,seed=1),'r128_s0':dict(R=128,seed=0)}

def hp(r):
    return tuple(float(f'{v:.4g}') for v in (3.953e4*U**-1.0141*N**.2735*r**.1199,107.5*U**-.8702*N**.3978*r**.6600))

def prediction(r,m):
    return 2.18+165/N**.298+1759/(U*r)**.408+117*(r-1)**.0791*(N/U**3.04)**.162-192/(N**.224*U**.137*r**.263)*(1-1/m)**1.12

def trainer_source():
    source=(UPSTREAM/'train.py').read_text()
    old='    os.makedirs(run_dir, exist_ok=True)'
    assert source.count(old)==1
    return source.replace(old,'    if os.path.exists(run_dir):\n        raise RuntimeError(f"Refusing existing run: {run_dir}")\n    os.makedirs(run_dir)')

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['plan','train']);p.add_argument('--case',choices=list(CASES));a=p.parse_args()
    BASE.mkdir(exist_ok=True)
    if a.stage=='plan':
        source=trainer_source();compile(source,str(BASE/'trainer.py'),'exec');(BASE/'trainer.py').write_text(source)
        prior=list(csv.DictReader(OLD_RUNS.open()));assert len(prior)==1 and int(prior[0]['seed'])==0
        info=json.loads((Path(prior[0]['path'])/'args.json').read_text())
        assert info['U']==20 and info['d']==11 and info['R']==64 and info['seed']==0 and len(info['snapshots'])==32
        assert (info['elr'],info['wd'])==hp(64) and info['device_batch_size']==40
        plan=dict(U=U,N=N,depth=D,width=704,total_parameters=348735574,
                  comparison='one independent 128-epoch trajectory vs two independent 64-epoch trajectories',
                  primary_arms=[dict(M=1,R=128,seeds=[0]),dict(M=2,R=64,seeds=[0,1])],
                  primary_metric='validation NLL after original score.py calibration selection',
                  training_compute_per_arm=6*U*N*128,effective_training_compute_per_arm=6*(SPE*491520)*N*128,
                  optimizer_updates_per_arm=SPE*128,processed_training_tokens_per_arm=SPE*491520*128,
                  paper_M2_threshold=1.4e4*U**1.9,paper_prediction_M1=prediction(128,1),paper_prediction_M2=prediction(64,2),
                  paper_predicted_M2_gain=prediction(128,1)-prediction(64,2),
                  prediction_caveat='U20M is below the published 25M minimum fit grid; prediction is not evidence of observed success',
                  reuse=dict(runs_csv=str(OLD_RUNS),actual_args=str(Path(prior[0]['path'])/'args.json'),seed=0,R=64,stage='single trajectory, no shared prefix'),
                  new_runs={k:dict(**c,eLR=hp(c['R'])[0],WD=hp(c['R'])[1]) for k,c in CASES.items()},
                  device_batch_size=40,grad_accum_steps=6,independent_initializations=True,shared_prefix_epochs=0,
                  upstream_commit=PIN,trainer_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  preregistration='Budget, seeds, architecture, HP law and original scoring fixed before launching new runs; do not switch seeds based on validation')
        (BASE/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        (BASE/'data_manifest.json').write_text((OUT/'u20_n100_b64/data_manifest.json').read_text())
        print(json.dumps(plan,indent=2));return
    assert a.case
    preflight()
    source=trainer_source();assert (BASE/'trainer.py').read_text()==source
    plan=json.loads((BASE/'plan.json').read_text());assert plan['trainer_sha256']==hashlib.sha256(source.encode()).hexdigest()
    manifest=json.loads((BASE/'data_manifest.json').read_text())
    for split,meta in manifest.items():
        path=DATA/f'{split}.bin';assert path.stat().st_size==meta['tokens']*2
        assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==meta['sha256']
    c=CASES[a.case];folder=BASE/a.case;folder.mkdir(exist_ok=True);csvpath=folder/'runs.csv'
    if csvpath.exists():
        rows=list(csv.DictReader(csvpath.open()))
        if len(rows)==1 and int(rows[0]['seed'])==c['seed']:
            info=json.loads((Path(rows[0]['path'])/'args.json').read_text())
            assert len(info['snapshots'])==c['R']//2 and info['snapshots'][-1]['step']==SPE*c['R']
            print('Preserve completed run',a.case,flush=True);return
        raise RuntimeError('Unexpected existing runs.csv')
    e,w=hp(c['R'])
    cmd=[sys.executable,str(BASE/'trainer.py'),'-U','20','-d','11','-R',str(c['R']),'-s',str(c['seed']),
         '-elr',str(e),'-wd',str(w),'--device-batch-size','40','--data-dir',str(DATA),
         '--runs-dir',str(folder/'runs'),'--runs-csv',str(csvpath)]
    print(' '.join(cmd),flush=True);subprocess.run(cmd,check=True)

if __name__=='__main__':main()
