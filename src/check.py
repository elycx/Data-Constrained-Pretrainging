"""Offline regression tests. No network, Torch, Slurm, or data required."""
import csv
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from inputs import ROOT, REF, digest
import training_recipe as rec
from merge import merge
from design import fitted_center
from search import FIRST, adjacent, multiplier


def test_merge(cp):
    def row(i,j):
        _,b=cp.point(cp.DEPTHS[0],65,40,i,j)
        loss=4.0 if (i,j)==(0,0) else 4.01
        return dict(b,gap=0,dev_nll=loss,test_nll=8-loss,val_nll=4.)
    data={k:v['sha256'] for k,v in REF['splits'].items()}
    data['train']=REF['nested']['sha256'][str(cp.U//10**6)]
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        spec=dict(seed=0,U=cp.U,data=data,
                  runtime=dict(attention='FA3',dynamic=False,autocast='bfloat16'),
                  models={str(d):dict(batch=cp.MICRO[d]) for d in cp.DEPTHS},
                  files={'src/training_recipe.py':digest(ROOT/'src/training_recipe.py')})
        (p/'manifest.json').write_text(json.dumps(spec))
        coords=sorted(set(FIRST)|set(adjacent(FIRST,(0,0))))
        with (p/'ensemble.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(row(0,0)))
            writer.writeheader()
            writer.writerows(row(*ij) for ij in coords)
        result=list(merge([p]))
        assert len(result)==1 and result[0]['i']==result[0]['j']=='0'
        try: list(merge([p,p]))
        except ValueError as exc: assert 'Duplicate' in str(exc)
        else: raise AssertionError('Duplicate accepted')


def check():
    if not __debug__:raise RuntimeError('Checks disabled')
    for n,expected in REF['upstream'].items():
        assert digest(ROOT/'upstream'/n)==expected, n
    subprocess.run([sys.executable,'-B',str(ROOT/'src/search.py')],check=True)
    for u,total in [(10,120720),(20,318720),(40,334824),(80,571992)]:
        with (ROOT/f'configs/u{u}/first_wave.csv').open(encoding='utf-8-sig') as f:
            records=list(csv.DictReader(f))
        os.environ.update(LS_U=str(u),LS_SEED='0',LS_RUNS=str(ROOT/'runs'))
        cp=importlib.reload(sys.modules['campaign']) if 'campaign' in sys.modules else importlib.import_module('campaign')
        depths={10:[7,8,9],20:[10,11,12,13],40:[14,15,16],80:[18,19,20]}[u]
        lengths={10:(65,97,129),20:(65,97,129),40:(49,65,97),80:(33,49,65)}[u]
        levels=(30,40,50) if u==80 else (40,50)
        shift=1 if u==80 else math.sqrt(2)
        assert sorted(cp.DEPTHS)==depths
        assert cp.LENGTHS==lengths and cp.LEVELS==levels
        s=rec.stride(cp.U)
        tasks=cp.next_groups([])[0]
        expected=[r for r in records if int(r['U_M'])==u]
        assert len(tasks)==len(expected)==4*len(depths)
        if u==20:
            assert cp.DEPTHS==[12,11,13,10]  # Preserve the original twelve task indices.
            cp.DEPTH_FILTER=10
            extra,decisions=cp.next_groups([])
            assert extra==tasks[12:] and len(decisions)==6
            cp.DEPTH_FILTER=None
        shared=0
        for index,(task,ref) in enumerate(zip(tasks,expected),1):
            assert task['key']==ref['task'] and int(ref['index'])==index
            assert task['pairs']==[[li,a] for li in lengths for a in levels]
            assert task['depth']==int(ref['depth'])
            lr,wd=fitted_center(u,task['depth'])
            lr*=multiplier(task['i'])
            wd*=multiplier(task['j'])
            assert math.isclose(float(ref['LR_multiplier']),lr*shift,rel_tol=1e-14)
            assert math.isclose(float(ref['peak_WD']),wd/shift,rel_tol=1e-14)
            assert math.isclose(float(ref['eLR']),lr*wd,rel_tol=1e-14)
            paths={}
            for c,b in cp.configs(task):
                expected_batch=next(bs for limit,bs in [(9,30),(11,40),(13,30),(17,24),(19,20),(21,12)] if c['depth']<=limit)
                assert c['device_batch']==int(ref['microbatch'])==expected_batch
                assert 240%c['device_batch']==0
                assert c['peak_lr_scale']==float(ref['LR_multiplier']) and c['peak_wd']==float(ref['peak_WD'])
                seq=list(rec.schedule(c,b['updates'],cp.U))
                assert seq[-1][0]==200+s*(10+c['LI'])
                assert sum(v[-1] for v in seq)==b['snapshots']==10+c['LI']
                assert rec.cost(c['N'],cp.U,len(seq))==b['C_actual']
                for step,lo,hi,ep,role,beta,lr,wd,snap in seq:
                    assert hi-lo==240 and hi==step*240 and beta==(.95 if ep<=10 else .97)
                    assert snap==(step>200 and (step-200)%s==0)
                    if step<=200: assert lr==wd==step/200
                    elif role=='decay':
                        x=((step-201)%s+1)/s
                        assert (lr,wd)==(1-(1-.08)*x,.7+(1-.7)*x)
                    else: assert lr==wd==1
                paths[c['id']]=seq
            assert len(paths)==int(ref['scores'])==len(lengths)*len(levels)
            root=cp.tree(paths)
            cp.check_full_tree(root)
            count=cp.counts(root)
            assert count==int(ref['training_updates'])
            shared+=count
        assert shared==total
        test_merge(cp)
        print('PASS',u,'M',len(tasks),'groups,',shared,'updates')


if __name__=='__main__':check()
