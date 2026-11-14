"""U=10M, N=50.9M non-embedding parameters, 128 model-epoch fork sweep."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from run import OUT, UPSTREAM, PIN, law
from fork_experiment import trainer_source

BASE=OUT/'u10_n50_b128'
DATA=OUT/'data'
U=10_000_000
D=8
N=49152*D**3+3219456*D
STEPS_PER_EPOCH=U//491520
CASES=['k80','k96','k112','k128']

def config(case):
    k=int(case[1:])
    r=(128+k)//2
    members=1 if k==128 else 2
    e,w=tuple(float(f'{x:.4g}') for x in (3.953e4*U**-1.0141*N**0.2735*r**0.1199,107.5*U**-0.8702*N**0.3978*r**0.6600))
    return dict(case=case,shared_epochs=k,epochs=r,tail_epochs=r-k,members=members,
                shared_seed=0,branch_seeds=[0] if members==1 else [0,1],eLR=e,WD=w,
                optimizer_updates=128*STEPS_PER_EPOCH,processed_training_tokens=128*STEPS_PER_EPOCH*491520,
                U=U,N=N,depth=D,width=64*D,steps_per_epoch=STEPS_PER_EPOCH,
                snapshots_per_member=r//2,shared_snapshots=max(0,k-r//2) if members==2 else 0,
                upstream_commit=PIN,device_batch_size=40,
                final_equal_definition='epochs 127 and 128 snapshots' if members==1 else 'final snapshot of each branch',
                schedule='complete member recipe from step 1; no restart at fork',
                calibration='full second-half snapshot history, shared snapshots included in each member')

def source_for(case):
    c=config(case); k=c['shared_epochs']
    s=trainer_source().replace('160',str(k*STEPS_PER_EPOCH))
    s=s.replace('shared epoch-8',f'shared epoch-{k}')
    # If the fork falls in the cyclic half, inherit the already evaluated common snapshots.
    old='    snapshots = []\n'
    assert s.count(old)==1
    s=s.replace(old,'''    snapshots = []
    if stage == "branch":
        import shutil
        prefix_dir = os.environ["FORK_PREFIX_DIR"]
        prefix_info = json.load(open(os.path.join(prefix_dir, "args.json")))
        snapshots = list(prefix_info["snapshots"])
        for split in ("val", "calib"):
            src = os.path.join(prefix_dir, f"{split}_nll.f16")
            if os.path.exists(src):
                shutil.copyfile(src, os.path.join(run_dir, f"{split}_nll.f16"))
''')
    return s

def run(cmd,**kwargs):
    print(' '.join(map(str,cmd)),flush=True)
    subprocess.run(list(map(str,cmd)),check=True,**kwargs)

def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['plan','train'])
    p.add_argument('--case',choices=CASES); p.add_argument('--device-batch-size',type=int,default=40); a=p.parse_args()
    assert a.device_batch_size>0 and 240%a.device_batch_size==0
    assert a.case
    c=config(a.case); c['device_batch_size']=a.device_batch_size; dest=BASE/a.case; dest.mkdir(parents=True,exist_ok=True)
    if a.stage=='plan':
        (BASE/'data_manifest.json').write_text((OUT/'data_manifest.json').read_text())
        source=source_for(a.case); compile(source,str(dest/'trainer.py'),'exec')
        (dest/'trainer.py').write_text(source)
        c['trainer_sha256']=hashlib.sha256(source.encode()).hexdigest()
        (dest/'plan.json').write_text(json.dumps(c,indent=2)+'\n'); print(json.dumps(c)); return
    common=['-U','10','-d','8','-R',str(c['epochs']),'-elr',str(c['eLR']),'-wd',str(c['WD'])]
    stage_dir=dest/('single' if c['members']==1 else 'branch')
    if a.stage=='train':
        from run import preflight
        preflight()
        data_manifest=json.loads((BASE/'data_manifest.json').read_text())
        for split in ('train','val','calib'):
            path=DATA/f'{split}.bin'
            assert path.stat().st_size==data_manifest[split]['tokens']*2
            assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==data_manifest[split]['sha256']
        assert (dest/'trainer.py').read_text()==source_for(a.case)
        stages=[('single',0)] if c['members']==1 else [('prefix',0),('branch',0),('branch',1)]
        for stage,seed in stages:
            folder=dest/stage; folder.mkdir(exist_ok=True); csvpath=folder/'runs.csv'
            rows=list(csv.DictReader(csvpath.open())) if csvpath.exists() else []
            if any(int(r['seed'])==seed for r in rows):
                print(f'Skip completed {stage} {seed}',flush=True); continue
            prefixes=list((dest/'prefix/runs').glob('*/args.json')) if stage=='branch' else []
            if stage=='branch': assert len(prefixes)==1
            run([sys.executable,dest/'trainer.py',*common,'-s',seed,'--device-batch-size',a.device_batch_size,
                 '--data-dir',DATA,'--runs-dir',folder/'runs','--runs-csv',csvpath],
                env={**os.environ,'FORK_STAGE':stage,'FORK_CHECKPOINT':str(dest/'shared.pt'),
                     'FORK_PREFIX_DIR':str(prefixes[0].parent) if prefixes else ''})
        return
if __name__=='__main__': main()
