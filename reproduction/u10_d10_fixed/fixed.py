"""Independent D10 q=1 runs, fixed Muon momentum and no prefix reuse."""
import os,sys
from pathlib import Path
from unittest.mock import patch
import tune
from train import q,read,atomic_json,digest
import train as t

OUT=q.OUT.parent/'d10_fixed95'
ARCHIVE=q.OUT/'u10_d10_l140_w60_a80_y30'
def config(params):
    l,w,a,y=params
    assert all(isinstance(i,int) for i in params)
    c=q.config('u10',10,l,w,a,y)
    q.verify(c)
    assert c['reuse']==c['seed']==0
    assert (c['warm'],c['epochs'],c['N'],c['leading'],c['E'],c['rows'],c['flops'])==(9,180,81346560,3993,4883,882933,999999240363048960)
    assert (c['C'],c['U'],c['q'],c['batch'])==(10**18,10**7,1,30)
    if params==[140,60,80,30]:assert read(ARCHIVE/'config.json')==c
    return dict(c,beta_min=.95,muon_momentum=.95,muon_beta2=.95,shared=0,end=180,
                params=params,momentum=[.95]*180,code=digest(__file__),trainer=digest(t.__file__),runner=digest(tune.__file__))

def fixed_beta(c,i,m):
    assert m==c['muon_momentum']==.95
    return .95

def run(index):
    name=f'trial{index:02d}'
    assert os.environ['SLURM_JOB_ID']
    assert int(os.environ.get('SLURM_ARRAY_TASK_ID',index))==index
    d=OUT/name
    with patch.object(tune,'SEARCH',OUT),patch.object(tune,'config',config),patch.object(tune,'ramp',fixed_beta):
        tune.run(name)
    seq=read(d/'complete.json')['snapshots']
    assert all(a['updates']==17+21*a['anchor'] and a['momentum']==.95 for a in seq)
    print('AUDITED',name,'fixed momentum 0.95','updates',seq[-1]['updates'])
if __name__=='__main__':run(int(sys.argv[1]))
