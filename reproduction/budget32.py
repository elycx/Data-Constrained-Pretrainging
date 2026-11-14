"""Equal-update 32 epoch budget sweep; single seed 0 or shared seed 0, branches 0/1."""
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

BASE=OUT/'budget32'
CASES=['single32','k16','k20','k24','k28']

def config(case):
    k=0 if case=='single32' else int(case[1:])
    r=32 if not k else (32+k)//2
    e,w=law(10_000_000,r)
    return dict(case=case,shared_epochs=k,epochs=r,tail_epochs=r-k,members=1 if not k else 2,
                shared_seed=0,branch_seeds=[0] if not k else [0,1],eLR=e,WD=w,
                optimizer_updates=640,processed_training_tokens=640*491520,
                snapshots_per_member=r//2,shared_snapshots=max(0,k-r//2),
                upstream_commit=PIN,device_batch_size=10,
                schedule='complete member recipe from step 1; no restart at fork',
                calibration='full second-half snapshot history, shared snapshots included in each member')

def source_for(case):
    c=config(case); k=c['shared_epochs']
    s=trainer_source().replace('160',str(k*20))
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
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['plan','train','score','summary'])
    p.add_argument('--case',choices=CASES); a=p.parse_args()
    if a.stage=='summary':
        data={case:json.loads((BASE/case/'results.json').read_text()) for case in CASES}
        (BASE/'results.json').write_text(json.dumps(data,indent=2)+'\n'); print(json.dumps(data,indent=2)); return
    assert a.case
    c=config(a.case); dest=BASE/a.case; dest.mkdir(parents=True,exist_ok=True)
    if a.stage=='plan':
        source=source_for(a.case); compile(source,str(dest/'trainer.py'),'exec')
        (dest/'trainer.py').write_text(source)
        c['trainer_sha256']=hashlib.sha256(source.encode()).hexdigest()
        (dest/'plan.json').write_text(json.dumps(c,indent=2)+'\n'); print(json.dumps(c)); return
    common=['-U','10','-d','6','-R',str(c['epochs']),'-elr',str(c['eLR']),'-wd',str(c['WD'])]
    stage_dir=dest/('single' if c['members']==1 else 'branch')
    if a.stage=='train':
        from run import preflight, validate_data
        preflight(); validate_data()
        assert (dest/'trainer.py').read_text()==source_for(a.case)
        stages=[('single',0)] if c['members']==1 else [('prefix',0),('branch',0),('branch',1)]
        for stage,seed in stages:
            folder=dest/stage; folder.mkdir(exist_ok=True); csvpath=folder/'runs.csv'
            rows=list(csv.DictReader(csvpath.open())) if csvpath.exists() else []
            if any(int(r['seed'])==seed for r in rows):
                print(f'Skip completed {stage} {seed}',flush=True); continue
            prefixes=list((dest/'prefix/runs').glob('*/args.json')) if stage=='branch' else []
            if stage=='branch': assert len(prefixes)==1
            run([sys.executable,dest/'trainer.py',*common,'-s',seed,'--device-batch-size','10',
                 '--data-dir',OUT/'data','--runs-dir',folder/'runs','--runs-csv',csvpath],
                env={**os.environ,'FORK_STAGE':stage,'FORK_CHECKPOINT':str(dest/'shared.pt'),
                     'FORK_PREFIX_DIR':str(prefixes[0].parent) if prefixes else ''})
        return
    import numpy as np
    rows=list(csv.DictReader((stage_dir/'runs.csv').open()))
    assert sorted(int(r['seed']) for r in rows)==list(range(c['members']))
    final=[]
    for row in sorted(rows,key=lambda r:int(r['seed'])):
        folder=Path(row['path']); info=json.loads((folder/'args.json').read_text())
        snaps=c['snapshots_per_member']; assert len(info['snapshots'])==snaps
        assert [x['step'] for x in info['snapshots']]==list(range((c['epochs']//2+1)*20,(c['epochs']+1)*20,20))
        for split in ('val','calib'):
            n=info[f'{split}_tokens']; path=folder/f'{split}_nll.f16'
            assert path.stat().st_size==snaps*n*2
            data=np.memmap(path,dtype=np.float16,mode='r',shape=(snaps,n))
            assert all(np.isfinite(x).all() for x in data)
            if c['shared_snapshots']:
                prefix_folder=next((dest/'prefix/runs').glob('*/args.json')).parent
                shared=np.memmap(prefix_folder/f'{split}_nll.f16',dtype=np.float16,mode='r',
                                 shape=(c['shared_snapshots'],n))
                assert np.array_equal(data[:c['shared_snapshots']],shared)
            if split=='val': final.append(data[-1].astype(np.float64))
    score_path=dest/'score_float64.py'
    score_path.write_text((UPSTREAM/'score.py').read_text().replace('np.float32','np.float64'))
    for m in range(1,c['members']+1):
        run([sys.executable,score_path,*common,'-M',m,'--runs-csv',stage_dir/'runs.csv','--scores-csv',dest/'scores.csv'])
    singles=[float(x.mean()) for x in final]
    mix=float((np.log(2)-np.logaddexp(-final[0],-final[1])).mean()) if len(final)==2 else singles[0]
    report=dict(config=c,final_single_nll=singles,final_single_mean_nll=float(np.mean(singles)),
                final_equal_ensemble_nll=mix,final_equal_ensemble_ppl=float(np.exp(mix)),
                ensemble_gain_nats=float(np.mean(singles))-mix,
                calibration_selected_snapshot_scores=list(csv.DictReader((dest/'scores.csv').open())),
                integrity='all snapshot sizes, steps and finite values verified; inherited shared NLL arrays exactly match prefix')
    (dest/'results.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
