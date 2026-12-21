"""Score the completed trajectory 163906 using its original, verified node-local packs."""
from q1_3e18 import *
import numpy as np
import socket
from cycle_grid import runtime as rt
assert os.environ['SLURM_JOB_ID'] and os.environ['SLURM_JOB_NODELIST']=='llm-node05'
old='163906'
key='formula'
folder=OUT/key
attempt=next(folder.glob('attempt_163906_*'))
c=config(key)
g=read(attempt/'complete.json')
selection=read(attempt/'selection.json')
assert c==read(folder/'config.json')==g['config']==selection['config']
assert selection['job']==old and not (folder/'result.json').exists()
seq=g['snapshots'];w=selection['weights']
assert len(w)==len(seq)==179 and min(w)>=0 and abs(sum(w)-1)<1e-9 and selection['gap']<=1e-7
assert [s['role'] for s in seq]==c['stages'] and all(s['job']==old for s in seq)
paths=[p for parent in (Path('/dev/shm'),Path('/tmp')) for p in parent.glob('q3_163906_*') if p.stat().st_uid==os.getuid() and not p.is_symlink()]
assert len(paths)==1
bulk=paths[0]
print('SOURCE',bulk)
for split,size in [('calib',2097152),('val',9998336)]:
    mix=np.zeros(size,dtype=np.float64)
    assert rt.pack_path(bulk,split).stat().st_size==sum(s[split]['bytes'] for s in seq)
    for s,wi in zip(seq,w,strict=True):
        vals=rt.read_snapshot(bulk,split,s)
        assert len(vals)==size and abs(-vals.mean(dtype=np.float64)-s[split]['nll'])<1e-8
        if wi>0:mix+=wi*np.exp(vals,dtype=np.float64)
    nll=-np.log(mix)
    assert np.isfinite(nll).all()
    print('HASH VERIFIED',split,len(seq),nll.mean())
    if split=='calib':assert abs(nll.mean()-selection['calibration_nll'])<1e-9
rows=nll.reshape(4882,2048).mean(axis=1)
res=dict(selection,train_job=old,validation_nll=float(rows.mean()),finished=time.time(),recovered=True)
res['job']=os.environ['SLURM_JOB_ID']
atomic_json(folder/'complete.json',g)
atomic_json(folder/'rows.json',rows.tolist())
atomic_json(folder/'result.json',res)
with patch.object(q,'OUT',OUT):audit(c)
print('VERIFIED',key,selection['calibration_nll'],res['validation_nll'],selection['active'])
slot=SLOTS/key
if (slot/'marker.json').is_file() and read(slot/'marker.json')==dict(key=key,job=old,completed=82):
    shutil.rmtree(slot)
