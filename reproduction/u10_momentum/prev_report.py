from prev_stage import ROOT,PRE,D,schedule,read,atomic_json
from audit import interval
import csv,os,subprocess,numpy as np
from collections import Counter
prefix,c=schedule()
s=read(D/'complete.json')['snapshots']
r=read(D/'result.json')
job=r['job']
raw=subprocess.check_output(['sacct','-X','-P','-j',job,'-o','JobID,State,Elapsed,ExitCode,AllocTRES'],text=True)
assert any(l.startswith(job+'|COMPLETED|') and '|0:0|' in l for l in raw.splitlines())
log=(D/f'slurm-{job}.out').read_text()
assert all(x in log for x in ['RESTORED AND VERIFIED','AUDITED previous stage','succeeded; releasing'])
assert c==read(D/'config.json')==read(D/'complete.json')['config']==r['config']
assert s[:97]==read(PRE/'complete.json')['snapshots']
assert [x['anchor'] for x in s]==list(range(1,227))
assert [x['updates'] for x in s]==[6+21*i for i in range(1,227)]
assert [x['role'] for x in s]==c['stages'] and [x['momentum'] for x in s]==c['momentum']
assert r['ids']==[f"{x['role']}-{x['anchor']}" for x in s]
for k in ['calib','val']:
    for path,seq in [(PRE,s[:97]),(D,s[97:])]:
        offset=0
        for x in seq:
            assert x[k]['offset']==offset
            offset+=x[k]['bytes']
        assert (path/f'{k}.f32.zst').stat().st_size==offset
a=np.array(read(D/'rows.json'))
assert a.shape==(4882,) and abs(a.mean()-r['validation_nll'])<1e-9
w=np.array(r['weights'])
assert len(w)==226 and w.min()>=0 and abs(w.sum()-1)<1e-9 and r['gap']<=1e-7
val=np.array([x['val']['nll'] for x in s])
best=int(np.argmin([x['calib']['nll'] for x in s]))
out=dict(job=job,flops=c['flops'],updates=s[-1]['updates'],cal=r['calibration_nll'],val=r['validation_nll'],gap=r['gap'],active=int((w>1e-10).sum()),ess=float(1/(w@w)),best_cal_epoch=best+1,single_val=float(val[best]),last_val=float(val[-1]),jensen_gap=float(w@val-a.mean()),mass=r['mass'],phase_mass=[float(x.sum()) for x in [w[:97],w[97:140],w[140:183],w[183:]]],transitions={},paired={})
data=[]
for i,x in enumerate(s):
    before='shared' if i<97 else s[i-1]['role']
    if i>=97:
        assert x['momentum']=={'stable':.97,'decay':.95}[before]
        key=before+'->'+x['role']
        v=out['transitions'].setdefault(key,dict(count=0,weight=0))
        v['count']+=1
        v['weight']+=float(w[i])
    data.append([i+1,before,x['role'],x['momentum'],x['calib']['nll'],x['val']['nll'],w[i]])
for name,folder in [('fixed95',ROOT/'b95'),('rise97',ROOT/'b97'),('rise99',ROOT/'b99'),('pair',ROOT.parent/'q1_pair')]:
    if name!='pair':assert read(folder/'complete.json')['snapshots'][:97]==s[:97]
    ref=np.array(read(folder/'rows.json'))
    delta=a-ref
    out['paired'][name]=dict(ref=float(ref.mean()),delta=float(delta.mean()),ci95=interval(delta,32))
with (D/'epochs.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['epoch','previous','stage','momentum','cal','val','weight']);writer.writerows(data)
(D/'accounting.psv').write_text(raw)
atomic_json(D/'comparison.json',out)
print(out)
