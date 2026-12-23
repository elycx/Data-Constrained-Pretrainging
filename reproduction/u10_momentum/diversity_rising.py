"""Matched snapshot subsets with fixed weights. Diagnostics only, never used to tune."""
import os, subprocess,hashlib
from pathlib import Path
import numpy as np
from train import ROOT,read,atomic_json
from audit import interval

def frame(d,s):
    info=s['val']
    with (d/'val.f32.zst').open('rb') as f:
        f.seek(info['offset'])
        raw=f.read(info['bytes'])
    decoded=subprocess.run(['zstd','-q','-d','-c'],input=raw,stdout=subprocess.PIPE,check=True).stdout
    v=np.frombuffer(decoded,dtype=np.uint8).reshape(4,-1).T.copy().view(np.float32).reshape(-1)
    assert len(v)==info['tokens']==9998336 and hashlib.sha256(v).hexdigest()==info['sha256']
    assert abs(-v.mean(dtype=np.float64)-info['nll'])<1e-8
    return v.astype(np.float64)

def main():
    samples={}
    result={}
    for key in ['b95','b97','b98','b99']:
        d=ROOT/key
        seq=[s for s in read(d/'complete.json')['snapshots'] if s['role']=='decay']
        assert len(seq)==56 and seq[0]['anchor']==98 and seq[-1]['anchor']==226
        epochs=[s['anchor'] for s in seq]
        if key=='b95':ref=epochs
        assert epochs==ref
        p,logp,sq=[np.zeros(9998336) for i in range(3)]
        subset={}
        for i,s in enumerate(seq,1):
            x=frame(d,s)
            logp+=x
            sq+=x*x
            p+=np.exp(x)
            if i in [28,56]:
                n=i if i==28 else i-28
                tag='early' if i==28 else 'late'
                if i==28:
                    prev=(p.copy(),logp.copy(),sq.copy())
                for label,count,a,b,c in ([(tag,n,p,logp,sq)] if i==28 else [
                    (tag,n,p-prev[0],logp-prev[1],sq-prev[2]),('all',i,p,logp,sq)]):
                    assert (a>0).all()
                    mean=-b/count
                    mix=-np.log(a/count)
                    var=c/count-mean**2
                    assert np.isfinite(mix).all() and var.min()>-1e-8
                    row=mix.reshape(-1,2048).mean(1)
                    stats=dict(count=count,mean_single=float(mean.mean()),ensemble=float(row.mean()),
                               jensen_gap=float((mean-mix).mean()),mean_logp_variance=float(var.mean()))
                    if key=='b95':samples[label]=row
                    else:
                        delta=row-samples[label]
                        stats.update(delta_vs_fixed=float(delta.mean()),ci95=interval(delta,32))
                    subset[label]=stats
        result[key]=subset
        print(key,subset)
    atomic_json(ROOT/'diversity_rising.json',dict(job=os.environ['SLURM_JOB_ID'],epochs=ref,uniform_decay=result))
if __name__=='__main__':main()
