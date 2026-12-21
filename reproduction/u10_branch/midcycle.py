"""Leave middle 2+3 cycles out of the candidate pool. Never modify source packs."""
import os,sys,gc
from concurrent.futures import ThreadPoolExecutor
from period_starts import engine,BASE,REF,DEST,BULK,read,check,trials,atomic_json
ROOT=DEST/'midcycle'
def inputs(label):
    folder,store=(DEST/trials[label]['key'],BULK) if label in trials else (REF,BULK.parent/'period_decay')
    raw=read(folder/'complete.json')
    c=raw['config']
    assert c==read(folder/'config.json')
    assert all(c[k]==v for k,v in BASE.items() if k not in ('start','prefix_epochs','reuse','key'))
    assert c['start']==round(int(label)*226/100)
    old=read(folder/'result.json')
    assert old['config']==dict(c,reuse=0)
    pre=read(folder.parent/'prefix/complete.json')['snapshots']
    assert len(pre)==c['reuse']
    rows=[(store/'prefix',s) for s in pre]+[(store/folder.name,s) for s in raw['snapshots']]
    assert len(rows)==len(old['weights'])==len(old['ids'])==226
    for i,(d,s) in enumerate(rows,1):
        assert s['anchor']==i and s['role']==engine.role(c,i)
        assert old['ids'][i-1]==f"{s['role']}-{i}"
        assert s['val']['tokens']==9998336 and s['calib']['tokens']==2097152
        if i in [c['reuse'],226]:
            for split in ('calib','val'):
                assert (d/f'{split}.f32.zst').stat().st_size==s[split]['offset']+s[split]['bytes']
    p=c['start']
    cycles=[0 if i<p else 1+(i-p)//5 for i in range(226)]
    plans={}
    for name,count in [('all',cycles[-1]),('full',(226-p)//5)]:
        cut=[i for i in range(1,count+1) if 4*count<=5*(2*i-1)<=6*count]
        drop=[i for i,k in enumerate(cycles) if k in cut]
        assert len(drop)==5*len(cut) and min(drop)>=p and max(drop)<225
        plans[name]=dict(count=count,cycles=cut,anchors=[i+1 for i in drop],removed_mass=sum(old['weights'][i] for i in drop),
                         removed_active=sum(old['weights'][i]>1e-10 for i in drop))
        print(label,name,count,cut,'anchors',1+min(drop),1+max(drop),'keep',226-len(drop))
    return folder,rows,old,plans

def run(label):
    import numpy as np
    from audit import interval,load
    from cim_fine.cim_select import Fits
    folder,rows,old,plans=inputs(label)
    target=ROOT/label
    target.mkdir(exist_ok=True,parents=True)
    def read_one(i,split):
        path,s=rows[i]
        with (path/f'{split}.f32.zst').open('rb') as f:return load(f,s[split])
    def stream(indices,split):
        it=iter(indices)
        with ThreadPoolExecutor(4) as pool:
            pending=[(i,pool.submit(read_one,i,split)) for i in list(indices)[:6]]
            it=iter(list(indices)[6:])
            while pending:
                i,job=pending.pop(0)
                j=next(it,None)
                if j is not None:pending.append((j,pool.submit(read_one,j,split)))
                yield i,job.result()
    solved={}
    needed=[i for i in range(226) if any(i+1 not in plan['anchors'] for plan in plans.values())]
    x=np.empty((len(needed),2097152),np.float32)
    lookup={i:j for j,i in enumerate(needed)}
    for i,v in stream(needed,'calib'):x[lookup[i]]=v
    print('CALIBRATION READY',x.shape)
    fits=Fits(x,[old['ids'][i] for i in needed],target/'fits')
    del x
    for name,plan in plans.items():
        keep=[i for i in needed if i+1 not in plan['anchors']]
        assert len(keep)==226-len(plan['anchors'])
        sol=fits.fit([lookup[i] for i in keep])
        assert sol['ids']==[old['ids'][i] for i in keep] and sol['gap']<=1e-7
        w=np.zeros(226)
        w[keep]=sol['weights']
        assert min(w)>=0 and abs(w.sum()-1)<1e-9 and sol['loss']>=old['calibration_nll']-1e-7
        assert not w[np.array(plan['anchors'])-1].any()
        solved[name]=w
        plan.update(cal=sol['loss'],gap=sol['gap'],fitted=len(keep),active=int((w>1e-10).sum()),weights=w.tolist())
        print('SOLVED',label,name,plan['cal'],plan['gap'],plan['active'],sol['seconds'])
    del fits
    gc.collect()
    solved['base']=np.asarray(old['weights'])
    mixtures={k:np.zeros(9998336) for k in solved}
    use=[i for i in range(226) if any(w[i]>0 for w in solved.values())]
    for idx,(i,v) in enumerate(stream(use,'val')):
        vec=np.exp(v,dtype=np.float64)
        for key,w in solved.items():
            if w[i]>0:mixtures[key]+=vec*w[i]
        if idx%50==0:print('VAL',idx+1,len(use))
    nll={key:-np.log(q).reshape(4882,2048).mean(1) for key,q in mixtures.items()}
    assert np.max(np.abs(nll['base']-read(folder/'rows.json')))<1e-9
    base=float(nll['base'].mean())
    assert abs(base-old['validation_nll'])<1e-10
    for name,plan in plans.items():
        d=nll[name]-nll['base']
        lo,hi=interval(d,32)
        assert np.isfinite(d).all()
        plan.update(val=float(nll[name].mean()),delta=float(d.mean()),lo95=lo,hi95=hi)
        print('RESULT',label,name,base,plan['val'],plan['delta'],lo,hi)
    atomic_json(target/'rows.json',{key:a.tolist() for key,a in nll.items()})
    atomic_json(target/'result.json',dict(label=label,source_job=old['job'],job=os.environ['SLURM_JOB_ID'],base=base,
            base_active=sum(w>1e-10 for w in old['weights']),plans=plans))

if __name__=='__main__':
    check()
    if sys.argv[1]=='plan':
        for label in ('30','40','50'):inputs(label)
    else:
        assert sys.argv[1] in ('30','40','50') and os.environ['SLURM_JOB_ID']
        run(sys.argv[1])
