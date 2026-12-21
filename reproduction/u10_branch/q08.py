"""Retune the q=0.8 power schedule using the same trainer as the q=1 sweep."""
import datetime
import fcntl
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from decimal import Decimal, localcontext
from unittest.mock import patch

import q1_joint as base
from q1_joint import SRC, ROOT, read, digest, atomic_json

OUT = base.OUT.parent / 'q08_tune'
linear_config = base.config

# Multipliers in hundredths. 77/40 matches 56 decay epochs, 85/40 matches A.
GRID = [
    (140,61,77,40), (140,61,85,40), (140,60,77,40),
    (137,60,77,40), (140,62,77,40), (140,60,85,40),
    (140,60,70,45), (140,60,77,45),
]
REFINE = [(142,60,70,45), (140,59,70,45), (140,60,64,45), (140,60,70,50)]

def schedule(A, y, prec):
    with localcontext() as ctx:
        ctx.prec = prec
        stages = ['prefix'] * 10
        total = Decimal(0)
        count = 0
        for j in range(216):
            z = Decimal(max(0,100*j-215*y)) / (215*(100-y))
            total += Decimal(A)/100 * z**Decimal('0.8')
            decay = total > count
            count += int(decay)
            assert count == math.ceil(total)
            stages.append('decay' if decay else 'stable')
        return stages

def config(label, d, l, w, A, y):
    assert (label,d)==('u10',9) and (l,w,A,y) in GRID+REFINE
    c = linear_config(label,d,l,w,A,y)
    assert (c['epochs'],c['warm']) == (226,10)
    stages = schedule(A,y,45)
    assert stages == schedule(A,y,80)
    assert stages.index('decay')+1 == c['first']
    c.update(q=0.8, stages=stages, decays=stages.count('decay'),
             source=digest(__file__), trainer=digest(SRC/'q1_joint.py'))
    return c

def plan():
    assert shutil.which('zstd') and shutil.which('sbatch')
    assert (ROOT/'.venv/bin/python').is_file()
    assert (SRC/'q08.sh').is_file()
    configs = [config('u10',9,*v) for v in GRID+REFINE]
    assert len({(c['lr'],c['wd'],tuple(c['stages'])) for c in configs})==len(configs)
    for y in (3,4):
        for a in (7,8):
            assert schedule(a*10,y*10,45)==[s[1] for s in base.history.schedule(y,a,8)]
    for c in configs:
        base.verify(c)
        if c['reuse']:
            folder=base.history.OUT/f"p{c['reuse']}"
            slot=read(folder/'work/restart.json')['slot']
            assert (folder/f'work/restart_{slot}.pt').stat().st_size>10**9
        if (c['A'],c['y']) == (.77,.4):
            assert c['decays']==56
        print(c['key'],c['first'],c['decays'],c['reuse'],c['flops'])
    for k,meta in configs[0]['data'].items():
        assert digest(base.data(10**7)/f'{k}.bin')==meta['sha256']
    return configs

def submit(configs, deadline):
    OUT.mkdir(exist_ok=True)
    path=OUT/'jobs.json'
    with (OUT/'submit.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs=read(path) if path.exists() else {}
        for c in configs:
            key=c['key']
            dest=OUT/key/'config.json'
            if any(j['key']==key for j in jobs.values()): continue
            if not dest.exists(): atomic_json(dest,c)
            assert read(dest)==c
            assert not (OUT/key/'result.json').exists()
            mins=78 if c['reuse']==97 else 116
            cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c8','--mem=64G',
                 '--gres=gpu:h100:1','-t',str(mins),'--deadline='+deadline,'--no-requeue',
                 '-J','q08_'+key[7:],'-o','slurm-%j.out','/cfs/software/slurm/session.sbatch',
                 'bash','reproduction/u10_branch/q08.sh',key]
            rec=dict(key=key,command=cmd,time=datetime.datetime.now().astimezone().isoformat(),
                     git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                     files={s:digest(SRC/s) for s in ('q08.py','q08.sh','q1_joint.py','power_third.py','period2h.py','frequency.py')},
                     environment='llmenv + .venv, torch 2.14.0+cu130, numpy 2.5.3, H100 BF16')
            msg=subprocess.check_output(cmd,cwd=ROOT,text=True).strip()
            jid=re.fullmatch(r'Submitted batch job (\d+)',msg).group(1)
            rec['log']=str(ROOT/f'slurm-{jid}.out')
            jobs[jid]=rec
            atomic_json(path,jobs)
            with (OUT/'jobs.txt').open('a') as log:
                print(rec['time'],shlex.join(cmd),msg,rec['log'],sep='\n',file=log)
            print(msg,key)

if __name__=='__main__':
    if sys.argv[1]=='plan':
        plan()
    elif sys.argv[1]=='submit':
        submit(plan(),sys.argv[2])
    else:
        assert os.environ['SLURM_JOB_ID']
        with patch.object(base,'config',config), patch.object(base,'OUT',OUT), patch.object(base,'STOP',base.engine.STOP):
            base.run(sys.argv[1])
