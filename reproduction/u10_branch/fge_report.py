"""Validate the 40% FGE run and quantify paired validation changes."""
import csv,os
import numpy as np
from audit import interval
from fge import cfg,pre,read,verify,phase,root,src,atomic_json

def write(name,rows):
    temp=root/(name+'.tmp')
    with temp.open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    temp.replace(root/name)

def report():
    verify()
    runs=read(root/'result.json')
    assert runs['config']==cfg
    fits=runs['fits']
    pool=read(src.DEST/'prefix/complete.json')['snapshots']
    for k,c in [('prefix',pre),('cycles',cfg)]:
        part=read(root/k/'complete.json')
        assert part['config']==c
        pool+=part['snapshots']
    assert len(pool)==226
    assert [s['anchor'] for s in pool]==list(range(1,227))
    assert all(s['role']==phase(cfg,s['anchor']) for s in pool)
    assert all(s['val']['tokens']==9998336 and s['calib']['tokens']==2097152 for s in pool)
    vectors={k:np.asarray(v) for k,v in read(root/'rows.json').items()}
    details=[]
    for s in pool:
        i=s['anchor']
        details.append(dict(anchor=i,epoch=i+(cfg['prefix_epochs']-90),role=s['role'],
            cycle=(i-89)//2 if i>90 else 0,val=s['val']['nll'],cal=s['calib']['nll'],
            **{k:f['weights'][i-1] for k,f in fits.items()}))
    stats=[]
    for key,k in [('all',226),('valleys',68),('prefix_valleys',158)]:
        f=fits[key]
        w=np.array(f['weights'])
        assert f['candidates']==k and w.shape==(226,) and min(w)>=0 and abs(sum(w)-1)<1e-9 and f['gap']<=1e-7
        assert f['ids']==[s['role']+'-'+str(s['anchor']) for s in pool]
        if key!='all':assert not w[91::2].any()
        if key=='valleys':assert not w[:90].any()
        assert np.allclose([w[:90].sum(),w[90::2].sum(),w[91::2].sum()],[f['mass'][r] for r in ('prefix','decay','rise')],atol=1e-11,rtol=0)
        assert vectors[key].shape==(4882,) and abs(vectors[key].mean()-f['validation_nll'])<1e-10
        stats.append(dict(name=key,candidates=k,active=int((w>1e-10).sum()),cal=f['calibration_nll'],val=f['validation_nll'],
            prefix_mass=w[:90].sum(),low_mass=w[90::2].sum(),high_mass=w[91::2].sum(),gap=f['gap']))
    assert stats[0]['cal']<=stats[2]['cal']+1e-7 and stats[2]['cal']<=stats[1]['cal']+1e-7
    matches={}
    for name in ['stable','control']:
        ref=src.DEST/'middle_stable'
        history=read(ref/'common/complete.json')['snapshots'][:22]
        matches[name]=68+sum(all(a[sp]['sha256']==b[sp]['sha256'] for sp in ('val','calib'))
                             for a,b in zip(history,pool[68:90],strict=True))
        r=read(ref/name/'result.json')
        assert all(cfg[k]==r['config'][k] for k in ('seed','N','lr','wd','peak_lr','peak_wd','flops','epochs','start','plan','code'))
        vectors[name]=np.asarray(read(ref/name/'rows.json'))
        assert abs(vectors[name].mean()-r['validation_nll'])<1e-10
    pairs=[]
    for a,b in [('all','control'),('all','stable'),('valleys','all'),('prefix_valleys','all'),('valleys','prefix_valleys')]:
        d=vectors[a]-vectors[b]
        lo,hi=interval(d,32)
        pairs.append(dict(A=a,B=b,delta=d.mean(),lo95=lo,hi95=hi))
    write('scores.csv',stats)
    write('snapshots.csv',details)
    write('paired.csv',pairs)
    crows=[dict(cycle=i+1,low=details[90+2*i]['val'],high=details[91+2*i]['val'],
                low_w=details[90+2*i]['all'],high_w=details[91+2*i]['all'],mass=details[90+2*i]['all']+details[91+2*i]['all']) for i in range(68)]
    write('cycles.csv',crows)
    print('verified',matches,stats,pairs)
    atomic_json(root/'verified.json',dict(matches=matches,source=runs['job'],job=os.environ['SLURM_JOB_ID']))
if __name__=='__main__':
    assert os.environ['SLURM_JOB_ID']
    report()
