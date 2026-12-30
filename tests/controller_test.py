"""Linux CPU integration test. Simulate only training in a private temporary directory."""
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import subprocess

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import controller
from inputs import REF, checked_sources


def simulate(cp,wave,indices,args,name):
    block=cp.get(cp.HOME/f'wave_{wave:04d}.json')['tasks']
    for index in indices:
        for c,b in cp.configs(block[index-1]):
            target=cp.OUT/c['id']
            cp.write_json(cp.HOME/'microbatch'/f"D{c['depth']}.json",
                          dict(batch=c['device_batch'],depth=c['depth'],
                               manifest=cp.digest((cp.HOME/'manifest.json').read_bytes())))
            cp.write_json(target/'config.json',dict(config=c,budget=b))
            # Each depth's dev winner is (0,0). Test would choose a different corner.
            loss=4.0 if (c['i'],c['j'])==(0,0) else 4.01
            result=dict(budget=b,weights=[1/b['snapshots']]*b['snapshots'],gap=0,
                        calib_nll=4,dev_nll=loss,test_nll=8-loss,val_nll=4,
                        active=1,ess=1,best_individual=4,mean_individual=4,
                        mean_gain=0,weighted_gain=0,job='synthetic-test')
            path=target/'M1/result.json'
            cp.write_json(path,result)
            cp.write_json(target/'complete.json',dict(key=c['id'],result_sha256=cp.digest(path.read_bytes())))


def main():
    u=int(sys.argv[1])
    with TemporaryDirectory() as root:
        os.environ.update(LS_RUNS=root,LS_U=str(u),LS_SEED='0')
        import campaign as cp
        groups=16 if u==20 else 12
        cells={10:18,20:24,40:18,80:27}[u]
        home=cp.HOME
        home.mkdir()
        data={k:v['sha256'] for k,v in REF['splits'].items()}
        data['train']=REF['nested']['sha256'][str(u)]
        spec=dict(seed=0,U=cp.U,depth=None,files=checked_sources(),data=data)
        spec.update(runtime=dict(attention='FA3',dynamic=False,autocast='bfloat16'),
                    models={str(d):dict(batch=cp.MICRO[d]) for d in cp.DEPTHS})
        cp.write_json(home/'manifest.json',spec)
        cp.write(home/'preflight.ok',cp.digest((home/'manifest.json').read_bytes()))
        args=SimpleNamespace(first_wave=True,local=False,parallel=3)
        controller.invoke('ls10.py','wave','--u',u)
        simulate(cp,1,[1,5],args,'fixture')
        todo=controller.pending(cp,1)
        assert todo==[i for i in range(1,groups+1) if i not in (1,5)]
        with patch.object(subprocess,'run',return_value=SimpleNamespace(returncode=75)) as fake:
            controller.execute(cp,1,todo,args,'fixture')
            cmd=fake.call_args.args[0]
            assert '--array='+','.join(map(str,todo))+'%3' in cmd
            assert cmd[0]=='sbatch' and cmd[-2:]==['1',str(u)]
        with patch.object(controller,'execute',side_effect=simulate) as fake:
            controller.drive(cp,args,'fixture')
            assert len(cp.records())==4*cells and fake.call_count==1
            assert not (home/'winners.csv').exists()
            args.first_wave=False
            controller.drive(cp,args,'fixture')
            assert len(cp.records())==7*cells and fake.call_count==2
            controller.drive(cp,args,'fixture')
            assert fake.call_count==2
        assert (home/'summary.md').is_file()
        with (home/'winners.csv').open() as f: winners=list(csv.DictReader(f))
        assert len(winners)==cells and all(r['i']==r['j']=='0' for r in winners)
        assert cp.get(home/'search_status.json')['stopped']==cells
        print(u,f'PASS synthetic controller: partial resume, {4*cells} initial points, {7*cells} scores, {cells} winners, idempotent')


if __name__=='__main__':main()
