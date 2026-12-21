"""Run the frozen D13 schedule as two shorter allocations around its original restart slot."""
import os,sys
from unittest.mock import patch
import q1_3e18 as base

class Saved(Exception):
    pass

def verify_slot(key):
    slot=base.SLOTS/key
    assert base.read(slot/'marker.json')['completed']==74
    ptr=base.read(slot/'work/restart.json')
    assert ptr['update']==ptr['snapshots']==74
    assert (slot/'work'/f"restart_{ptr['slot']}.pt").stat().st_size>10**9
    for split in ('calib','val'):
        assert (slot/f'{split}.f32.zst').stat().st_size>0

def save_then_exit(bulk,c,model,opt,i,b,snaps):
    assert c['key']=='larger' and i==74 and len(snaps)==74
    original(bulk,c,model,opt,i,b,snaps)
    verify_slot('larger')
    raise Saved

if __name__=='__main__':
    assert os.environ['SLURM_JOB_ID']
    key='larger'
    original=base.backup
    if sys.argv[1]=='first':
        if (base.SLOTS/key/'marker.json').exists():verify_slot(key)
        else:
            try:
                with patch.object(base,'backup',save_then_exit):base.run(key)
            except Saved:pass
            else:raise RuntimeError('Did not reach checkpoint')
        print('VERIFIED first 74 epochs')
    elif sys.argv[1]=='last':
        verify_slot(key)
        base.run(key)
    else:raise ValueError(sys.argv[1])
