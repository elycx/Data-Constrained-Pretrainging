#!/usr/bin/env python3
"""Four-run pilot using the pinned official implementation; plan needs only stdlib."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'upstream'
OUT = ROOT / 'reproduction' / 'outputs'
PIN = '43e3588795c96b161909f09e56b87316f1579770'
U, D, R = 10_000_000, 6, 16
N = 49152 * D**3 + 3219456 * D

def law(u, r):
    return tuple(float(f'{v:.4g}') for v in (
        3.953e4 * u**-1.0141 * N**0.2735 * r**0.1199,
        107.5 * u**-0.8702 * N**0.3978 * r**0.6600))

def configurations():
    # Fixed HPs at an in-range reference rung, then transfer to the pilot rung.
    return {'fixed': law(50_000_000, 4), 'transfer': law(U, R)}

def command(stage, arm=None, batch=4, members=1):
    base = [sys.executable, str(UPSTREAM / f'{stage}.py')]
    if stage == 'prepare_data':
        return base + ['--train-tokens', str(U), '--data-dir', str(OUT / 'data')]
    elr, wd = configurations()[arm]
    base += ['-U', '10', '-d', str(D), '-R', str(R), '-elr', str(elr), '-wd', str(wd),
             '--runs-csv', str(OUT / arm / 'runs.csv')]
    if stage == 'train':
        base += ['-s', '0,1', '--device-batch-size', str(batch),
                 '--data-dir', str(OUT / 'data'), '--runs-dir', str(OUT / arm / 'runs')]
    else:
        base += ['-M', str(members), '--scores-csv', str(OUT / arm / 'scores.csv')]
    return base

def manifest(batch):
    return dict(upstream_commit=PIN, nominal_unique_train_tokens=U,
                effective_train_tokens_per_epoch=U//491520*491520,
                N=N, depth=D, width=384, epochs=R, seeds=[0,1], training_runs=4,
                optimizer_steps_per_run=U//491520*R, snapshots_per_run=R//2,
                approximate_training_flops=4*6*N*(U//491520*491520)*R,
                device_batch_size=batch, grad_accum_steps=240//batch,
                arms={k:dict(eLR=e, WD=w, lr_multiplier=e/w) for k,(e,w) in configurations().items()},
                status='planned; no measured results')

def preflight():
    actual = subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip()
    if actual != PIN:
        raise SystemExit(f'Upstream revision mismatch: {actual}')
    try:
        import torch
    except ImportError:
        raise SystemExit('Training blocked: install upstream/requirements.txt in a CUDA environment; PyTorch is missing.')
    if not torch.cuda.is_available():
        raise SystemExit('Training blocked: no CUDA GPU available.')
    if not torch.cuda.is_bf16_supported():
        raise SystemExit('Training blocked: GPU must support BF16.')
    print(json.dumps(dict(torch=torch.__version__,gpu=torch.cuda.get_device_name()),ensure_ascii=False))

def validate_data():
    expected = {'train':U, 'val':10_000_000}
    info = {}
    for split in ('train','val','calib'):
        p = OUT/'data'/f'{split}.bin'
        if not p.exists() or p.stat().st_size % 2:
            raise SystemExit(f'Missing or invalid token file: {p}')
        count = p.stat().st_size//2
        if split in expected and count != expected[split]:
            raise SystemExit(f'{split}: expected {expected[split]} tokens, got {count}')
        if count < 2049:
            raise SystemExit(f'{split} is too short')
        info[split] = dict(tokens=count, sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) if hasattr(hashlib,'file_digest') else dict(tokens=count,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    (OUT/'data_manifest.json').write_text(json.dumps(info,indent=2)+'\n')

def execute(cmd):
    print(shlex.join(cmd),flush=True)
    subprocess.run(cmd,cwd=UPSTREAM,check=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['plan','check','prepare','train','score'])
    p.add_argument('--device-batch-size',type=int,default=4)
    a=p.parse_args()
    if a.device_batch_size<=0 or 240%a.device_batch_size:
        p.error('device batch size must be a positive divisor of 240')
    OUT.mkdir(parents=True,exist_ok=True)
    if a.stage=='plan':
        data=manifest(a.device_batch_size)
        (OUT/'plan.json').write_text(json.dumps(data,indent=2)+'\n')
        print(json.dumps(data,indent=2))
        for arm in configurations():
            print(shlex.join(command('train',arm,a.device_batch_size)))
    elif a.stage=='check': preflight()
    elif a.stage=='prepare':
        execute(command('prepare_data')); validate_data()
    elif a.stage=='train':
        preflight(); validate_data()
        # Official trainer deletes existing NLL files: refuse accidental overwrites.
        for arm in configurations():
            if (OUT/arm/'runs').exists() or (OUT/arm/'runs.csv').exists():
                raise SystemExit(f'Existing {arm} outputs; move them before rerunning (no checkpoint resume upstream).')
        (OUT/'executed_plan.json').write_text(json.dumps(manifest(a.device_batch_size),indent=2)+'\n')
        for arm in configurations():
            (OUT/arm).mkdir(parents=True,exist_ok=True)
            execute(command('train',arm,a.device_batch_size))
    elif a.stage=='score':
        for arm in configurations():
            for members in (1,2): execute(command('score',arm,members=members))
        execute([sys.executable,str(ROOT/'reproduction'/'summarize.py')])

if __name__=='__main__': main()
