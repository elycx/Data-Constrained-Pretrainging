"""Check each run, refit without 146-175 for the trajectory comparison, and report."""
import csv
import gc
import os
import sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from audit import load,interval
from middle_stable import out,old,src,check,pool,role,configs,read,atomic_json,first,last

def check_run(arm):
    c=configs[arm]
    rows=pool(arm)
    ref=read(out/arm/'result.json')
    assert ref['config']==dict(c,reuse=0)
    assert ref['gap']<=1e-7 and abs(sum(ref['weights'])-1)<1e-9 and min(ref['weights'])>=0
    assert len(rows)==226 and len(ref['weights'])==226
    for i,(path,s) in enumerate(rows,1):
        assert s['anchor']==i and s['role']==role(c,i)
        assert ref['ids'][i-1]==s['role']+'-'+str(i)
    return rows,ref

def fit_mask(arm):
    from cim_fine.cim_select import Fits
    rows,ref=check_run(arm)
    dst=out/arm/'without_middle'
    dst.mkdir(exist_ok=True)
    if (dst/'result.json').exists():
        assert (dst/'rows.json').exists()
        return
    keep=[i for i in range(226) if not first<=i+1<=last]
    assert len(keep)==196
    def data(indices,split):
        def fetch(i):
            path,s=rows[i]
            with (path/f'{split}.f32.zst').open('rb') as f:
                return load(f,s[split])
        with ThreadPoolExecutor(4) as pool:
            for j in range(0,len(indices),8):
                piece=indices[j:j+8]
                yield from zip(piece,pool.map(fetch,piece))
    x=np.empty((196,2097152),np.float32)
    for j,(i,v) in enumerate(data(keep,'calib')):
        assert keep[j]==i
        x[j]=v
    print('CALIBRATION',arm,x.shape)
    fit=Fits(x,[ref['ids'][i] for i in keep],dst/'fits')
    sol=fit.fit(list(range(196)))
    w=np.zeros(226)
    w[keep]=sol['weights']
    assert abs(w.sum()-1)<1e-9 and w.min()>=0 and sol['gap']<=1e-7
    assert sol['loss']>=ref['calibration_nll']-1e-7 and not w[145:175].any()
    del fit,x
    gc.collect()
    q=np.zeros(9998336)
    baseline=np.zeros_like(q)
    for i,v in data([j for j in range(226) if w[j]>0 or ref['weights'][j]>0],'val'):
        p=np.exp(v,dtype=np.float64)
        q+=w[i]*p
        baseline+=ref['weights'][i]*p
    def vector(pred):
        return -np.log(pred).reshape(4882,2048).mean(1)
    assert np.max(np.abs(vector(baseline)-read(out/arm/'rows.json')))<1e-9
    seq=vector(q)
    assert np.isfinite(seq).all()
    atomic_json(dst/'rows.json',seq.tolist())
    atomic_json(dst/'result.json',dict(validation_nll=float(seq.mean()),calibration_nll=sol['loss'],
        weights=w.tolist(),gap=sol['gap'],fitted=196,job=os.environ['SLURM_JOB_ID']))
    print('REFIT',arm,seq.mean(),seq.mean()-ref['validation_nll'])

def write(name,items):
    tmp=out/(name+'.tmp')
    with tmp.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(items[0]))
        wr.writeheader()
        wr.writerows(items)
    tmp.replace(out/name)
def report():
    summary=[]
    seq={}
    weights=[]
    def add(key,r,v,masked):
        w=np.asarray(r['weights'])
        vec=np.asarray(v)
        assert w.shape==(226,) and min(w)>=0 and abs(w.sum()-1)<1e-9
        assert not masked or w[145:175].sum()==0
        assert vec.shape==(4882,) and abs(vec.mean()-r['validation_nll'])<1e-9
        seq[key]=vec
        summary.append(dict(name=key,calibration=r['calibration_nll'],validation=vec.mean(),
            candidates=196 if masked else 226,active=int((w>1e-10).sum()),prefix_mass=w[:90].sum(),
            early_mass=w[90:145].sum(),middle_mass=w[145:175].sum(),late_mass=w[175:].sum(),
            middle_active=int((w[145:175]>1e-10).sum()),gap=r['gap']))
    add('original',read(old/'result.json'),read(old/'rows.json'),False)
    prev=src.DEST/'midcycle/40'
    r=read(prev/'result.json')['plans']['all']
    assert r['anchors']==list(range(first,last+1))
    add('original_mask',dict(r,validation_nll=r['val'],calibration_nll=r['cal']),read(prev/'rows.json')['all'],True)
    matched=(out/'control/result.json').exists()
    for arm in (['control','stable'] if matched else ['stable']):
        rows,r=check_run(arm)
        add(arm,r,read(out/arm/'rows.json'),False)
        base=out/arm/'without_middle'
        fit=read(base/'result.json')
        add(arm+'_mask',fit,read(base/'rows.json'),True)
        for i,(_,s) in enumerate(rows):
            weights.append(dict(arm=arm,anchor=i+1,epoch=i+1+src.SPEC['leading']/4883,role=s['role'],
                val=s['val']['nll'],cal=s['calib']['nll'],w=r['weights'][i],w_mask=fit['weights'][i]))
    if matched:
        assert pool('control')[:145]==pool('stable')[:145]
    else:
        assert read(out/'common/compare.json')['matches']==77
    compare=[('stable','original'),('stable','original_mask'),('stable_mask','original_mask'),('stable_mask','stable')]
    if matched:
        compare.extend([('stable','control'),('stable','control_mask'),('stable_mask','control_mask'),('control_mask','control'),('control','original')])
    diffs=[]
    for a,b in compare:
        d=seq[a]-seq[b]
        lo,hi=interval(d,32)
        diffs.append(dict(A=a,B=b,delta=d.mean(),lo95=lo,hi95=hi))
    write('scores.csv',summary)
    write('snapshots.csv',weights)
    write('paired.csv',diffs)
    print(*summary,*diffs,sep='\n')

if __name__=='__main__':
    assert os.environ['SLURM_JOB_ID']
    check()
    for arg in sys.argv[1:]:
        if arg=='report':report()
        else:
            assert arg in ('control','stable')
            fit_mask(arg)
