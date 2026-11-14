"""Pinned trainer adaptation: shared epochs 1-8, independent data order at 9-20."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from run import ROOT, UPSTREAM, OUT, PIN, law

DEST = OUT / 'fork20_shared8'

def trainer_source():
    source = (UPSTREAM/'train.py').read_text()
    def replace(old, new):
        nonlocal source
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    replace('    os.makedirs(run_dir, exist_ok=True)', '''    if os.path.exists(run_dir):
        raise RuntimeError(f"Refusing existing run: {run_dir}")
    os.makedirs(run_dir)''')
    replace('    compiled = torch.compile(model, dynamic=False)', '''    stage = os.environ["FORK_STAGE"]
    checkpoint_path = os.environ["FORK_CHECKPOINT"]
    start_step = 0
    if stage == "branch":
        checkpoint = torch.load(checkpoint_path, map_location="cuda", weights_only=False)
        assert checkpoint["step"] == 160
        assert checkpoint["recipe"] == (args.R, elr, wd, device_batch_size)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = checkpoint["step"]
        # Branch-specific stochasticity: independently shuffled training rows.
        torch.manual_seed(seed)
        print(f"Loaded common checkpoint at step {start_step}; branch seed {seed}")
        del checkpoint
    compiled = torch.compile(model, dynamic=False)''')
    replace('\n    x, y = next(train_loader)\n', '''
    if start_step:
        train_loader.epoch = start_step // steps_per_epoch
        train_loader.pos = train_loader.steps_per_epoch
    x, y = next(train_loader)
''')
    replace('    for step in range(1, total_steps + 1):', '    for step in range(start_step + 1, (160 if stage == "prefix" else total_steps) + 1):')
    replace('    info.update(snapshots=snapshots, train_minutes=(time.time() - t0) / 60)', '''    if stage == "prefix":
        assert not os.path.exists(checkpoint_path)
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        step=160, recipe=(args.R, elr, wd, device_batch_size),
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all()),
                   checkpoint_path + ".tmp")
        os.replace(checkpoint_path + ".tmp", checkpoint_path)
        print(f"Saved shared epoch-8 model and optimizer: {checkpoint_path}")
    info.update(stage=stage, shared_seed=0, start_step=start_step,
                snapshots=snapshots, train_minutes=(time.time() - t0) / 60)''')
    return source

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage', choices=['plan','train','score'])
    a=p.parse_args()
    elr,wd=law(10_000_000,20)
    if a.stage=='plan':
        DEST.mkdir(parents=True,exist_ok=True)
        source=trainer_source()
        (DEST/'trainer.py').write_text(source)
        plan=dict(upstream_commit=PIN, trainer_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  epochs=20, shared_epochs=8, shared_seed=0, branch_seeds=[0,1],
                  eLR=elr, WD=wd, lr_multiplier=elr/wd, warmup_steps=40,
                  precycle_steps=200, total_steps_per_member=400,
                  executed_optimizer_steps=640, baseline_optimizer_steps=640,
                  processed_tokens=640*491520, device_batch_size=10,
                  optimizer_state_inherited=True, schedule_restarted=False,
                  branch_randomness='independent data reshuffles for epochs 9-20',
                  environment='project .venv inheriting llmenv')
        (DEST/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        print(json.dumps(plan,indent=2))
        return
    common=['-U','10','-d','6','-R','20','-elr',str(elr),'-wd',str(wd)]
    if a.stage=='train':
        from run import preflight, validate_data
        preflight(); validate_data()
        assert subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip()==PIN
        assert (DEST/'trainer.py').read_text()==trainer_source()
        for stage, seeds in [('prefix','0'),('branch','0'),('branch','1')]:
            runs=DEST/stage
            # Completed stages are preserved and skipped, never partially overwritten.
            csvpath=runs/'runs.csv'
            existing=list(csv.DictReader(csvpath.open())) if csvpath.exists() else []
            if any(r['seed']==seeds for r in existing):
                print(f'Skipping completed {stage} seed {seeds}',flush=True)
                continue
            runs.mkdir(exist_ok=True)
            subprocess.run([sys.executable,str(DEST/'trainer.py'),*common,'-s',seeds,
                            '--device-batch-size','10','--data-dir',str(OUT/'data'),
                            '--runs-dir',str(runs/'runs'),'--runs-csv',str(csvpath)],
                           env={**os.environ,'FORK_STAGE':stage,'FORK_CHECKPOINT':str(DEST/'shared_epoch8.pt')},check=True)
    else:
        # Match prior float64 audit and avoid float32 probability underflow.
        score_source=(UPSTREAM/'score.py').read_text().replace('np.float32', 'np.float64')
        score_path=DEST/'score_float64.py'
        score_path.write_text(score_source)
        for m in (1,2):
            subprocess.run([sys.executable,str(score_path),*common,'-M',str(m),
                            '--runs-csv',str(DEST/'branch/runs.csv'),
                            '--scores-csv',str(DEST/'scores.csv')],check=True)
        import numpy as np
        rows=list(csv.DictReader((DEST/'branch/runs.csv').open()))
        assert sorted(r['seed'] for r in rows)==['0','1']
        final=[]
        for row in sorted(rows,key=lambda r:int(r['seed'])):
            folder=Path(row['path']); info=json.loads((folder/'args.json').read_text())
            assert len(info['snapshots'])==10 and info['snapshots'][-1]['step']==400
            for split in ('val','calib'):
                n=info[f'{split}_tokens']; path=folder/f'{split}_nll.f16'
                assert path.stat().st_size==10*n*2
                data=np.memmap(path,dtype=np.float16,mode='r',shape=(10,n))
                assert all(np.isfinite(x).all() for x in data)
                if split=='val': final.append(data[-1].astype(np.float64))
        singles=[float(x.mean()) for x in final]
        mix=float((np.log(2)-np.logaddexp(-final[0],-final[1])).mean())
        baseline=json.loads((OUT/'results.json').read_text())['transfer']
        report=dict(final_single_nll=singles, final_single_mean_nll=float(np.mean(singles)),
                    final_equal_ensemble_nll=mix, final_equal_ensemble_ppl=float(np.exp(mix)),
                    ensemble_gain_nats=float(np.mean(singles))-mix,
                    baseline_2x16_nll=baseline['final_equal_ensemble_nll'],
                    improvement_nats=baseline['final_equal_ensemble_nll']-mix,
                    calibration_selected_snapshot_scores=list(csv.DictReader((DEST/'scores.csv').open())))
        (DEST/'results.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2))

if __name__=='__main__': main()
