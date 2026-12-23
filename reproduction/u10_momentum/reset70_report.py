"""Validate reset, exact control and one-step beta zero on a common 161-epoch prefix."""
import csv,io,subprocess
import numpy as np
from audit import interval
import reset70 as z, reset70_controls as ctrl
from reset70 import GRID,D,PRE,read,atomic_json
base=GRID/'s98_d98'
test=read(D/'complete.json')['snapshots']
old=read(base/'complete.json')['snapshots']
common=test[:161]
assert common[:97]==read(PRE/'complete.json')['snapshots']
assert read(D/'before_reset/work/restart.json')['update']==161
hash_equal=[all(x[k]['sha256']==y[k]['sha256'] for k in ['calib','val']) for x,y in zip(old[:161],common,strict=True)]
print('Old prefix first differing epoch',next((i+1 for i,f in enumerate(hash_equal) if not f),None))
trials=[('reset',D,z.schedule()[1])]
for i in (1,2):
    name,c=ctrl.schedule(i)
    trials.append((name,GRID/name,c))
jobs={name:read(p/'result.json')['job'] for name,p,c in trials}
raw=subprocess.check_output(['sacct','-X','-P','-j',','.join(jobs.values()),'-o','JobID,JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,NodeList'],text=True)
acct={r['JobIDRaw']:r for r in csv.DictReader(io.StringIO(raw),delimiter='|')}
(D/'accounting.psv').write_text(raw)
metrics={}; rows={}; epochs=[]
for name,p,c in trials:
    rec=acct[jobs[name]]
    assert rec['State']=='COMPLETED' and rec['ExitCode']=='0:0'
    log=(D/('slurm-'+rec['JobID']+'.out')).read_text()
    assert all(x in log for x in ['RESTORED AND VERIFIED','AUDITED','succeeded; releasing'])
    if name=='reset':
        assert 'RESET VERIFIED 1365 4752' in log and 'RESET ALL 162 3387' in log and 'REBUILT ALL 162 3408 21' in log
    else:
        assert 'HISTORY INTACT 3387' in log and 'CONTROL VERIFIED' in log
        assert ('ZERO STEP 3388' in log)==(name=='zero3388')
    s=z.ref.verify(p.name,c)
    assert s[:161]==common and len(s)==226
    r=read(p/'result.json')
    w=np.asarray(r['weights'])
    assert len(w)==226 and w.min()>=0 and abs(w.sum()-1)<1e-9 and r['gap']<=1e-7
    assert r['ids']==[f"{x['role']}-{x['anchor']}" for x in s]
    for k,nt in [('val',9998336),('calib',2097152)]:
        off=0
        for v in s[97 if name=='reset' else 161:]:
            assert v[k]['offset']==off and v[k]['tokens']==nt
            off+=v[k]['bytes']
        assert (p/(k+'.f32.zst')).stat().st_size==off
    rows[name]=np.array(read(p/'rows.json'))
    assert rows[name].shape==(4882,) and abs(rows[name].mean()-r['validation_nll'])<1e-9
    single=np.array([x['val']['nll'] for x in s])
    best=int(np.argmin([x['calib']['nll'] for x in s]))
    a=dict(name=name,job=rec['JobID'],cal=r['calibration_nll'],val=r['validation_nll'],active=int(sum(w>1e-10)),ess=float(1/(w@w)),best_cal_epoch=best+1,single_val=float(single[best]),val162=float(single[161]),last=float(single[-1]),weighted_single=float(w@single),gain=float(w@single-rows[name].mean()),phase1=float(w[:97].sum()),phase2=float(w[97:161].sum()),phase3=float(w[161:].sum()),decay_weight=r['mass']['decay'],flops=c['flops'])
    print(a)
    metrics[name]=a
    for i,(x,wi) in enumerate(zip(s,w),1):
        assert x.get('optimizer_steps',x['updates'])==x['updates']-(3387 if name=='reset' and i>=162 else 0)
        assert x.get('reset_before',False)==(name=='reset' and i==162)
        mb=x.get('first_step_beta',x['momentum'])
        assert mb==(0 if i==162 and name=='zero3388' else x['momentum'])
        epochs.append(dict(name=name,epoch=i,stage=x['role'],beta_first=mb,beta_remaining=x['momentum'],reset=x.get('reset_before',False),updates=x['updates'],adam_step=x.get('optimizer_steps',x['updates']),cal=x['calib']['nll'],val=x['val']['nll'],weight=float(wi)))
for k in ['s98_d98','s97_d98']:rows[k]=np.array(read(GRID/k/'rows.json'))
rows['pair']=np.asarray(read(GRID.parent.parent/'q1_pair/rows.json'))
pairs={}
for a,b in [('reset','keep161'),('zero3388','keep161'),('reset','zero3388'),('reset','s98_d98'),('reset','s97_d98'),('zero3388','s97_d98'),('zero3388','pair')]:
    delta=rows[a]-rows[b]
    pairs[a+' - '+b]=dict(delta=float(delta.mean()),ci95=interval(delta,32))
for f,records in [('scores',list(metrics.values())),('epochs',epochs)]:
    with (D/(f+'.csv')).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=records[0].keys())
        w.writeheader();w.writerows(records)
atomic_json(D/'comparison.json',dict(metrics=metrics,paired=pairs,old_prefix_equal=hash_equal))
print(pairs)
