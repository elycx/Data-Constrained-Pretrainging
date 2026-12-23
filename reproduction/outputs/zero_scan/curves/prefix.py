import csv,os,sys,json,gc,time
from pathlib import Path
import scan
from scan import read,atomic_json
import numpy as np
dest=Path(__file__).resolve().parent
def runs():
    first=None
    for k,p in [('keep',scan.origin.GRID/'keep161'),('twice',scan.path(30)),('once177',scan.path(3)),('once162',scan.REF),('once11',scan.path(5))]:
        r=read(p/'result.json')
        snaps=read(p/'complete.json')['snapshots']
        assert len(snaps)==226
        if first is None:first=snaps[:161]
        assert first==snaps[:161]
        homes=[None]+[scan.PRE]*97+[scan.origin.D]*64+[p]*65
        assert r['config']['shared']==161
        assert all((d/'val.f32.zst').exists() and (d/'calib.f32.zst').exists() for d in set(homes[1:]))
        yield k,r,snaps,homes
def main():
    import torch
    from cycle_grid import runtime as rt
    from cim_fine.cim_select import Fits
    print('START',time.time(),torch.cuda.get_device_name(),torch.__version__)
    vv=torch.empty((226,9998336),dtype=torch.float64,device='cuda')
    xx=np.empty((226,2097152),dtype=np.float32)
    results=[];shared=[]
    for k,r,snaps,homes in runs():
        t0=time.time()
        for i in range(0 if k=='keep' else 161,226):
            s=snaps[i]
            assert s['anchor']==i+1
            xx[i]=rt.read_snapshot(homes[i+1],'calib',s)
            values=rt.read_snapshot(homes[i+1],'val',s)
            assert abs(-values.mean(dtype=np.float64)-s['val']['nll'])<1e-8
            vv[i].copy_(torch.from_numpy(values)).exp_()
            if (i+1)%50==0:print('LOADED',k,i+1,time.time()-t0)
        fits=Fits(xx,r['ids'],dest/'fits'/k)
        assert fits.backend=='cuda'
        rows=list(shared)
        for n in range(1 if k=='keep' else 162,227):
            fit=fits.fit(list(range(n)))
            weights=torch.as_tensor(fit['weights'],device='cuda',dtype=torch.float64)
            assert fit['gap']<=1e-7 and abs(weights.sum().item()-1)<1e-9 and weights.min().item()>=0
            val=float(-(weights@vv[:n]).log_().mean().item())
            assert np.isfinite(val)
            rows.append(dict(epoch=n,cal=fit['loss'],val=val,gap=fit['gap'],ess=1./(weights@weights).item(),latest=weights[-1].item()))
            if n%20==0 or n==226:print('SCORE',k,n,round(val,8),time.time()-t0)
        assert len(rows)==226
        print('CHECK',k,rows[-1]['val']-r['validation_nll'])
        assert abs(rows[-1]['val']-r['validation_nll'])<1e-6
        if k=='keep':shared=rows[:161]
        results.extend(dict(run=k,**row) for row in rows)
        atomic_json(dest/(k+'.json'),rows)
        del fits
        gc.collect()
    with (dest/'ensemble.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=results[0].keys());wr.writeheader();wr.writerows(results)
    print('VERIFIED',len(results))
if __name__=='__main__':
    for k,r,s,d in runs():print(k,r['validation_nll'])
    if 'check' not in sys.argv:
        assert os.environ['SLURM_JOB_ID']
        main()
