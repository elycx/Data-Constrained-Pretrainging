"""Retune the q=1.2 power schedule using the same trainer as the q=1 sweep."""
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

OUT = base.OUT.parent / 'q12_tune'
linear_config = base.config

# Multipliers in hundredths. Matched-count controls at y=.40, .45 and .50.
GRID = [
    (140,61,85,40), (140,61,94,40),
    (140,60,85,30), (140,60,92,35),
    (140,60,85,40), (140,60,94,40),
    (140,60,86,45), (140,60,86,50),
]

def grid():
    path = OUT/'refine.json'
    if not path.exists():
        return GRID
    extra = [tuple(r) for r in read(path)['params']]
    assert len(extra)==4 and len(set(GRID+extra))==12
    return GRID+extra

def schedule(A, y, prec):
    with localcontext() as ctx:
        ctx.prec = prec
        stages = ['prefix'] * 10
        total = Decimal(0)
        count = 0
        for j in range(216):
            z = Decimal(max(0,100*j-215*y)) / (215*(100-y))
            total += Decimal(A)/100 * z**Decimal('1.2')
            decay = total > count
            count += int(decay)
            assert count == math.ceil(total)
            stages.append('decay' if decay else 'stable')
        return stages

def config(label, d, l, w, A, y):
    assert (label,d)==('u10',9) and (l,w,A,y) in grid()
    c = linear_config(label,d,l,w,A,y)
    assert (c['epochs'],c['warm']) == (226,10)
    stages = schedule(A,y,45)
    assert stages == schedule(A,y,80)
    assert stages.index('decay')+1 == c['first']
    c.update(q=1.2, stages=stages, decays=stages.count('decay'),
             source=digest(__file__), trainer=digest(SRC/'q1_joint.py'))
    return c

def plan():
    assert shutil.which('zstd') and shutil.which('sbatch')
    assert (ROOT/'.venv/bin/python').is_file()
    assert (SRC/'q12.sh').is_file()
    configs = [config('u10',9,*v) for v in grid()]
    assert len({(c['lr'],c['wd'],tuple(c['stages'])) for c in configs})==len(configs)
    for c in configs:
        total = 0.
        for j,stage in enumerate(c['stages'][10:]):
            before = math.ceil(total)
            total += c['A']*max(0.,(j/215-c['y'])/(1-c['y']))**1.2
            assert (math.ceil(total)>before)==(stage=='decay')
        base.verify(c)
        if c['reuse']:
            folder=base.history.OUT/f"p{c['reuse']}"
            slot=read(folder/'work/restart.json')['slot']
            assert (folder/f'work/restart_{slot}.pt').stat().st_size>10**9
        expected = {(.94,.40):56,(.86,.45):47,(.86,.50):43}
        assert c['decays']==expected.get((c['A'],c['y']), c['decays'])
        print(c['key'],c['first'],c['decays'],c['reuse'],c['flops'])
    for k,meta in configs[0]['data'].items():
        assert digest(base.data(10**7)/f'{k}.bin')==meta['sha256']
    return configs

def submit(configs, retry=None):
    OUT.mkdir(exist_ok=True)
    path=OUT/'jobs.json'
    with (OUT/'submit.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        jobs=read(path) if path.exists() else {}
        for c in configs:
            key=c['key']
            dest=OUT/key/'config.json'
            if retry is not None:
                if key!=retry: continue
                prev=next(i for i in reversed(jobs) if jobs[i]['key']==key)
                state=subprocess.check_output(['sacct','-X','-nP','-j',prev,'-o','State'],text=True).strip().split()[0]
                assert state in ('FAILED','PREEMPTED','TIMEOUT','NODE_FAIL','CANCELLED','OUT_OF_MEMORY')
            elif any(j['key']==key for j in jobs.values()): continue
            assert len({j['key'] for j in jobs.values()}|{key})<=12
            if not dest.exists(): atomic_json(dest,c)
            assert read(dest)==c
            assert not (OUT/key/'result.json').exists()
            mins=math.ceil(124*(226-c['reuse'])/226)+6
            cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c8','--mem=64G',
                 '--gres=gpu:h100:1','-t',str(mins),'--no-requeue',
                 '-J','q12_'+key[7:],'-o','slurm-%j.out','/cfs/software/slurm/session.sbatch',
                 'bash','reproduction/u10_branch/q12.sh',key]
            rec=dict(key=key,stage=1 if (round(c['lr']*100),round(c['wd']*100),round(c['A']*100),round(c['y']*100)) in GRID else 2,command=cmd,time=datetime.datetime.now().astimezone().isoformat(),
                     git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                     files={s:digest(SRC/s) for s in ('q12.py','q12.sh','q1_joint.py','power_third.py','period2h.py','frequency.py')},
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
        submit(plan(),*sys.argv[2:])
    else:
        assert os.environ['SLURM_JOB_ID']
        with patch.object(base,'config',config), patch.object(base,'OUT',OUT), patch.object(base,'STOP',base.engine.STOP):
            base.run(sys.argv[1])
