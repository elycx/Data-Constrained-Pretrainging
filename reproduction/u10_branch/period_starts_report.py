"""Validate the two shifted schedules and the two existing 50% references."""
import os,csv
import numpy as np
from period_starts import DEST,BULK,BASE,REF,OLD,P,engine,read,check,trials
from audit import interval

def save(name,rows):
    dst=DEST/name
    tmp=dst.with_suffix('.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(dst)

def run():
    assert os.environ['SLURM_JOB_ID']
    check()
    pre=read(DEST/'prefix/complete.json')['snapshots']
    assert len(pre)==P
    rows=[]
    details=[]
    vectors={}
    for label,path in [('30',DEST/trials['30']['key']),('40',DEST/trials['40']['key']),('50',REF),('50-old',OLD)]:
        c=read(path/'config.json')
        r=read(path/'result.json')
        assert r['config']==dict(c,reuse=0)
        assert all(c[k]==v for k,v in BASE.items() if k not in ('key','start','prefix_epochs','reuse'))
        group=read(path/'complete.json')
        assert group['config']==c
        if label in trials:
            assert c==trials[label]
            for key,part in [('prefix',pre),(c['key'],group['snapshots'])]:
                for split in ('calib','val'):
                    end=0
                    for s in part:
                        assert s[split]['offset']==end
                        end+=s[split]['bytes']
                    assert (BULK/key/f'{split}.f32.zst').stat().st_size==end
            seq=pre+group['snapshots']
        elif path==REF:
            seq=read(REF.parent/'prefix/complete.json')['snapshots']+group['snapshots']
        else:
            seq=group['snapshots']
        assert [s['anchor'] for s in seq]==list(range(1,227))
        roles=[engine.role(c,i) for i in range(1,227)]
        assert [s['role'] for s in seq]==roles
        assert r['ids']==[f'{t}-{i}' for i,t in enumerate(roles,1)]
        w=np.array(r['weights'])
        assert w.shape==(226,) and w.min()>=0 and abs(w.sum()-1)<1e-9 and r['gap']<=1e-7
        v=np.asarray(read(path/'rows.json'))
        assert v.shape==(4882,) and abs(v.mean()-r['validation_nll'])<1e-9
        vectors[label]=v
        p=c['start']
        out=dict(target_pct=label,source_job=r['job'],flops=c['flops'],prefix_epochs=c['prefix_epochs'],
                 actual_pct=c['prefix_epochs']/(c['prefix_epochs']+226-p)*100,
                 suffix_epochs=226-p,cycles=(226-p)//5,tail=(226-p)%5,
                 cal=r['calibration_nll'],val=r['validation_nll'],fitted=len(w),
                 positive=int((w>0).sum()),above_1e_10=int((w>1e-10).sum()),gap=r['gap'],
                 matches_68=sum(all(x[sp]['sha256']==y[sp]['sha256'] for sp in ['val','calib']) for x,y in zip(pre,seq[:P],strict=True)))
        for t in ('prefix','decay','stable'):
            ix=np.array(roles)==t
            out[t+'_count']=int(ix.sum())
            out[t+'_mass']=w[ix].sum()
            assert abs(out[t+'_mass']-r['mass'][t])<1e-9
        out['D1_mass']=w[p::5].sum()
        out['D2_mass']=w[p+1::5].sum()
        assert abs(out['D1_mass']+out['D2_mass']-out['decay_mass'])<1e-9
        rows.append(out)
        for i,x in enumerate(w,1):
            details.append(dict(target_pct=label,anchor=i,role=roles[i-1],weight=x,cycle=(i-p-1)//5+1 if i>p else 0))
        print('RESULT',label,out['val'],out['above_1e_10'],out['matches_68'])
    save('scores.csv',rows)
    save('weights.csv',details)
    contrasts=[]
    for a,b in [('30','40'),('30','50'),('40','50'),('30','50-old'),('40','50-old')]:
        d=vectors[a]-vectors[b]
        lo,hi=interval(d,32)
        contrasts.append(dict(A=a,B=b,difference_A_minus_B=d.mean(),lo95=lo,hi95=hi))
        print('DIFF',a,b,d.mean(),lo,hi)
    save('paired.csv',contrasts)
    print('DONE',len(rows),len(details))

if __name__=='__main__':run()
