"""Run the seed-0 LS10 search on Slurm, or serially on one allocated GPU."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from inputs import ROOT
from ls10 import read_wave

PYTHON = sys.executable


def option(key, default=None):
    return os.getenv('LS'+os.environ['LS_U']+'_'+key, default)


def invoke(script,*args,**kwargs):
    return subprocess.run([PYTHON,'-B',str(ROOT/'src'/script),*map(str,args)],
                          cwd=ROOT,check=True,**kwargs)


def parse():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--plan',action='store_true',help='Show frozen first wave without training')
    mode.add_argument('--check',action='store_true',help='Prepare data and run CPU preflight only')
    mode.add_argument('--local',action='store_true',help='Use one already allocated GPU without sbatch')
    p.add_argument('--first-wave',action='store_true',help='Stop after the first wave of four optimizer pairs per depth')
    p.add_argument('--parallel',type=int,default=4,help='Slurm array concurrency limit')
    a=p.parse_args()
    if a.parallel<1: p.error('Use a positive concurrency limit')
    return a


def pending(cp,wave):
    sha=cp.digest((cp.HOME/'manifest.json').read_bytes())
    block=read_wave(cp,cp.HOME/f'wave_{wave:04d}.json',sha)
    return [i for i,t in enumerate(block,1) if not all(
        (cp.OUT/c['id']/'complete.json').is_file() for c,b in cp.configs(t))]


def execute(cp,wave,indices,args,name):
    if args.local:
        for idx in indices:
            try:
                invoke('ls10.py','run','--u',cp.MILLIONS,'--wave',wave,'--index',idx,'--assigned')
            except subprocess.CalledProcessError as exc:
                if exc.returncode!=75: raise
                if int(os.environ.get('SLURM_JOB_END_TIME','9999999999'))-time.time()<1500:
                    raise SystemExit('Allocation ending. Rerun in a fresh allocation to resume.')
                return
        return
    cmd=['sbatch','--wait','--parsable','--job-name='+name,'--nodes=1','--ntasks=1',
         '--cpus-per-task=8','--mem=96G','--gres='+option('GRES','gpu:h100:1'),
         '--time='+option('TIME','23:50:00'),'--chdir='+str(ROOT),
         '--array='+','.join(map(str,indices))+'%'+str(args.parallel),
         '--output='+str(cp.HOME/'logs'/f'wave{wave}-%A_%a.out')]
    for key in ('PARTITION','ACCOUNT','QOS'):
        value=option(key)
        if value: cmd.append('--'+key.lower()+'='+value)
    cmd += [str(ROOT/'worker.slurm'),PYTHON,str(wave),str(cp.MILLIONS)]
    print('Submitting',name,'wave',wave,'indices',indices,flush=True)
    with (cp.HOME/'submissions.log').open('a') as log:
        print(time.strftime('%FT%T%z'),json.dumps(cmd),file=log,flush=True)
        # sbatch --wait exits after the whole array. Code 75 signals a saved checkpoint.
        ret=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
    if ret.returncode not in (0,75):
        raise SystemExit(f'Array failed ({ret.returncode}). Check submissions.log and logs/, then rerun.')
    if ret.returncode==0 and pending(cp,wave):
        raise RuntimeError('Array exited successfully with missing results')


def finalize(cp):
    # merge runs in isolation because it loads each export's campaign module.
    output=invoke('merge.py',cp.HOME,stdout=subprocess.PIPE,text=True).stdout
    rows=list(csv.DictReader(io.StringIO(output)))
    if len(rows)!=len(cp.CELLS):
        raise RuntimeError('Search is incomplete')
    data=io.StringIO()
    writer=csv.DictWriter(data,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    cp.write(cp.HOME/'winners.csv',data.getvalue())
    summary=[f'# U{cp.MILLIONS} · seed 0 · LS10','',
             '每个组合按 dev ensemble NLL 选点，损失单位为 nats/token。','',
             '| D | LI | A | LR 倍率 | 峰值 WD | dev | test | val | C / 1e18 |',
             '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        nums=[r[k] for k in ('depth','LI','A')]+[f'{float(r[k]):.6f}' for k in
            ('lr_multiplier','peak_wd','dev_nll','test_nll','val_nll')]+[f'{int(r["C_actual"])/1e18:.4f}']
        summary.append('| '+' | '.join(nums)+' |')
    cp.write(cp.HOME/'summary.md','\n'.join(summary)+'\n')
    print('Complete:',cp.HOME/'summary.md')


def drive(cp,args,name):
    while True:
        if (cp.HOME/'STOP').exists(): raise SystemExit('Paused by STOP')
        waves=sorted(cp.HOME.glob('wave_*.json'))
        wave=len(waves)
        if wave and not (cp.HOME/f'wave_{wave:04d}.json').exists():
            raise RuntimeError('Non-contiguous wave files')
        indices=pending(cp,wave) if wave else []
        if not indices:
            invoke('ls10.py','report','--u',cp.MILLIONS)
            status=cp.get(cp.HOME/'search_status.json')
            if status['stopped']==len(cp.CELLS):
                finalize(cp)
                return
            if args.first_wave and wave:
                print('Initial scores available:',cp.HOME/'ensemble.csv')
                return
            invoke('ls10.py','wave','--u',cp.MILLIONS)
            wave+=1
            indices=pending(cp,wave)
            if not indices: raise RuntimeError('Empty wave')
        if args.first_wave and wave>1:
            print('First wave already complete')
            return
        if int(os.environ.get('SLURM_JOB_END_TIME','9999999999'))-time.time()<1500 and args.local:
            raise SystemExit('Please resume in a longer allocation')
        execute(cp,wave,indices,args,name)


def main():
    args=parse()
    from grid import DEPTHS
    u=int(os.environ['LS_U'])
    if u not in DEPTHS: raise ValueError('Unsupported data size')
    if not __debug__: raise RuntimeError('Do not use python -O')
    if args.plan:
        print((ROOT/f'configs/u{u}/first_wave.csv').read_text(encoding='utf-8-sig'))
        print((ROOT/f'configs/u{u}/costs.csv').read_text(encoding='utf-8-sig'))
        return
    import fcntl
    os.environ.update(LS_SEED='0')
    for key,default in [('LS_RUNS','runs'),('LS_DATA','data')]:
        os.environ[key]=str(Path(os.getenv(key,ROOT/default)).resolve())
    import campaign as cp
    cp.HOME.mkdir(exist_ok=True,parents=True)
    (cp.HOME/'logs').mkdir(exist_ok=True)
    name=f'ls{u}-'+hashlib.sha256(str(cp.HOME).encode()).hexdigest()[:10]
    with (cp.HOME/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not args.check and not args.local:
            if not shutil.which('sbatch') or not shutil.which('squeue'):
                raise SystemExit('Slurm unavailable. Use --local inside an existing GPU allocation.')
            import pwd
            owner=pwd.getpwuid(os.getuid()).pw_name
            live=subprocess.check_output(['squeue','-h','-u',owner,'-n',name,'-o','%i'],text=True)
            if live.strip():raise SystemExit('Existing array still active: '+live.strip())
        if (cp.HOME/'STOP').exists():raise SystemExit('Paused by STOP')
        invoke('check.py')
        source=option('SOURCE')
        invoke('prepare.py','--u',u,*(['--source',source] if source else []))
        invoke('ls10.py','check','--u',cp.MILLIONS)
        if args.check: return
        drive(cp,args,name)


if __name__=='__main__':main()
