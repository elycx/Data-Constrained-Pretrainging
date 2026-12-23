"""Report the seven previous-epoch policies. Hold validation rows paired across frozen runs."""
import numpy as np
import csv, subprocess,io
from prev_grid import GRID,ROOT,PRE,PAIRS,read,schedule,verify,old
from train import atomic_json
from audit import interval
raw=subprocess.check_output(['sacct','-X','-P','-j','168556,168450,168646','-o','JobID,JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode,NodeList'],text=True)
acct={x['JobID']:x for x in csv.DictReader(io.StringIO(raw),delimiter='|')}
trials=[('s97_d95',old.D,old.schedule()[1],'168450')]
for i in range(1,5):
    name,pre,c=schedule(i)
    verify(name,c)
    trials.append((name,GRID/name,c,'168556_'+str(i)))
import prev_extra as extra
for i in range(1,3):
    name,pre,c=extra.schedule(i)
    extra.verify(name,c)
    trials.append((name,GRID/name,c,'168646_'+str(i)))
metrics={};rows={};epochs=[]
for name,d,c,job in trials:
    s=read(d/'complete.json')['snapshots']
    fit=read(d/'result.json')
    assert fit['config']==c and s[:97]==read(PRE/'complete.json')['snapshots']
    rec=acct[job]
    assert rec['State']=='COMPLETED' and rec['ExitCode']=='0:0' and rec['JobIDRaw']==fit['job']
    log=((d if d==old.D else GRID)/('slurm-'+job+'.out')).read_text()
    assert 'RESTORED AND VERIFIED' in log and 'AUDITED' in log and 'succeeded; releasing' in log
    w=np.array(fit['weights'])
    assert len(s)==len(w)==226 and min(w)>=0 and abs(sum(w)-1)<1e-9 and fit['gap']<=1e-7
    assert fit['ids']==[f"{x['role']}-{x['anchor']}" for x in s]
    rows[name]=np.array(read(d/'rows.json'))
    assert len(rows[name])==4882 and abs(rows[name].mean()-fit['validation_nll'])<1e-10
    for k,n in [('calib',2097152),('val',9998336)]:
        off=0
        for z in s[97:]:
            assert z[k]['tokens']==n and z[k]['offset']==off
            off+=z[k]['bytes']
        assert (d/f'{k}.f32.zst').stat().st_size==off
    vals=np.array([x['val']['nll'] for x in s])
    best=int(np.argmin([x['calib']['nll'] for x in s]))
    a=dict(name=name,job=job,after_stable=c['after_stable'],after_decay=c['after_decay'],cal=fit['calibration_nll'],val=fit['validation_nll'],active=int((w>1e-10).sum()),ess=float(1/(w@w)),gap=fit['gap'],best_cal_epoch=best+1,single_val=float(vals[best]),last_val=float(vals[-1]),weighted_single=float(w@vals),gain=float(w@vals-rows[name].mean()),first97=float(w[:97].sum()),decay_mass=fit['mass']['decay'],steps=s[-1]['updates'],flops=c['flops'])
    for p in ['stable','decay']:
        for t in ['stable','decay']:
            idx=[i for i in range(97,226) if s[i-1]['role']==p and s[i]['role']==t]
            a[p+'_to_'+t]=float(w[idx].sum())
    for i,(x,wi) in enumerate(zip(s,w)):
        before='shared' if i<97 else s[i-1]['role']
        assert x['momentum']==(.95 if i<97 else c['after_'+before])
        epochs.append(dict(name=name,epoch=i+1,prev=before,stage=x['role'],mu=x['momentum'],cal=x['calib']['nll'],val=x['val']['nll'],weight=float(wi)))
    metrics[name]=a
for name in ['b95','b97','b99']:
    assert read(ROOT/name/'complete.json')['snapshots'][:97]==read(PRE/'complete.json')['snapshots']
    rows[name]=np.array(read(ROOT/name/'rows.json'))
rows['pair']=np.array(read(ROOT.parent/'q1_pair/rows.json'))
rank=sorted(metrics.values(),key=lambda x:x['cal'])
best=rank[0]['name']
paired={}
for name in metrics:
    paired[name]={}
    for ref in rows:
        if name==ref:continue
        diff=rows[name]-rows[ref]
        paired[name][ref]=dict(ref=float(rows[ref].mean()),delta=float(diff.mean()),ci95=interval(diff,32))
for filename,items in [('scores',rank),('epochs',epochs)]:
    with (GRID/('all_'+filename+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=items[0].keys())
        writer.writeheader();writer.writerows(items)
(GRID/'all_accounting.psv').write_text(raw)
atomic_json(GRID/'all_comparison.json',dict(selected=best,metrics=metrics,paired=paired))
for r in rank:
    print(r['name'],*(round(r[k],6) for k in ['cal','val','active','ess','single_val','last_val','gain']))
print('SELECTED',best,paired[best])
