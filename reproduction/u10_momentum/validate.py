"""Reconcile single-trajectory runs, seed-specific prefix provenance and paired validation."""
from pathlib import Path
import subprocess, csv, json, os, math, sys
import numpy as np
from audit import interval
from train import ROOT,BASE,read,atomic_json,digest
from tune import SEARCH
jobs='167788,167789,167790,167809,167810,167925,167981,167982,167983,168043,168045'
order=[60,70,80,90,94,95,96,97,98,99]
def audit_run(d,stats):
    record=read(d/'complete.json')
    c=record['config']
    r=read(d/'result.json')
    s=record['snapshots']
    w=np.array(r['weights'])
    assert c==r['config']==read(d/'config.json')
    assert c['data']==read(BASE/'config.json')['data'] and c['U']==10**7 and c['C']==10**18 and .99999e18<c['flops']<=1e18
    assert c['rows']==c['epochs']*c['E']+c['leading'] and c['epochs']==len(s)==len(w)
    assert c['code']==digest(Path(__file__).with_name('tune.py' if d.name.startswith('trial') else 'train.py'))
    assert r['gap']<=1e-7 and w.min()>=0 and abs(sum(w)-1)<1e-9
    assert [x['anchor'] for x in s]==list(range(1,len(s)+1))
    assert [x['role'] for x in s]==c['stages']
    assert [x['momentum'] for x in s]==c['momentum']
    assert all(x['updates']==math.ceil(c['leading']/240)+i*21 for i,x in enumerate(s,1))
    assert r['ids']==[f"{x['role']}-{x['anchor']}" for x in s]
    m=c['beta_min']
    for i,x in enumerate(s,1):
        f=max(0,((i-c['warm']-1)/(c['epochs']-c['warm']-1)-c['y'])/(1-c['y']))
        assert abs(.95+(m-.95)*f-x['momentum'])<1e-12
    seed=c['seed']
    prefix=(ROOT if seed==0 else ROOT/'seed1')/'prefix97'
    if c['shared']:
        assert c['shared']==97 and s[:97]==read(prefix/'complete.json')['snapshots']
    for split,length in [('calib',2097152),('val',9998336)]:
        assert all(x[split]['tokens']==length for x in s)
        for folder,seq in [(prefix,s[:c['shared']]),(d,s[c['shared']:])]:
            if not seq:continue
            offset=0
            for x in seq:
                assert x[split]['offset']==offset
                offset+=x[split]['bytes']
            assert (folder/f'{split}.f32.zst').stat().st_size==offset
    ptr=read(d/'work/restart.json')
    assert ptr['update']==ptr['snapshots']==len(s) and ptr['row']==c['rows']
    assert (d/'work'/f"restart_{ptr['slot']}.pt").stat().st_size>100000000
    jid=r['job']
    j=stats[jid]
    assert j['State']=='COMPLETED' and j['ExitCode']=='0:0'
    log=d.parent/('slurm-'+j['JobID']+'.out')
    text=log.read_text()
    assert 'VERIFIED' in text and 'succeeded; releasing' in text
    if c['shared']:assert 'RESTORED AND VERIFIED' in text
    assert all(x['job']==jid for x in s[c['shared']:])
    cal=np.array([x['calib']['nll'] for x in s])
    val=np.array([x['val']['nll'] for x in s])
    best=int(cal.argmin())
    rows=np.array(read(d/'rows.json'))
    assert len(rows)==4882 and abs(rows.mean()-r['validation_nll'])<1e-10
    assert np.isfinite(rows).all() and sum(w>1e-10)==sum(r['active'].values())
    cuts=np.array_split(w[c['first']-1:],3)
    physical=c['flops']-(c['leading']+97*c['E'])*(c['flops']//c['rows']) if c['shared'] else c['flops']
    a=dict(run=str(d.relative_to(ROOT)),seed=seed,job=j['JobID'],job_id_raw=jid,beta_end=m,depth=c['depth'],N=c['N'],lr=c['lr'],wd=c['wd'],A=c['A'],y=c['y'],peak_lr=c['peak_lr'],peak_wd=c['peak_wd'],first=c['first'],decays=c['decays'],epochs=len(s),steps=s[-1]['updates'],shared=c['shared'],flops=c['flops'],new_flops=physical,cal=r['calibration_nll'],val=r['validation_nll'],active=int(sum(w>1e-10)),ess=float(1/(w@w)),gap=r['gap'],best_cal_epoch=best+1,single_val=float(val[best]),last_val=float(val[-1]),gain_vs_single=float(val[best]-rows.mean()),weighted_single=float(w@val),jensen_gap=float(w@val-rows.mean()),decay_mass=r['mass']['decay'],pre=float(w[:c['first']-1].sum()),early=float(cuts[0].sum()),middle=float(cuts[1].sum()),late=float(cuts[2].sum()))
    return a,rows,[[a['run'],seed,x['anchor'],x['role'],x['momentum'],x['calib']['nll'],x['val']['nll'],wi] for x,wi in zip(s,w)]

def verify(final):
    confirm='--confirmed' in sys.argv
    extra=int(confirm)
    if confirm:
        assert read(ROOT/'verified.json')['selected_seed0']=='search/trial05'
    raw=subprocess.check_output(['sacct','-X','-P','-j',jobs+(',168173' if confirm else ''),'-o','JobID,JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode,NodeList,Start,End'],text=True)
    stats={x['JobIDRaw']:x for x in csv.DictReader(raw.splitlines(),delimiter='|')}
    dirs=[ROOT/f'b{i}' for i in order]+[SEARCH/f'trial{i:02d}' for i in range(1,8)]+[ROOT/'seed1'/f'b{i}' for i in [95,97,99]]
    if confirm:dirs.append(ROOT/'seed1/trial05')
    rows={'history95':np.array(read(BASE/'rows.json')),'pair':np.array(read(ROOT.parent/'q1_pair/rows.json'))}
    assert abs(rows['pair'].mean()-4.295268314709586)<1e-10
    records={}
    series=[]
    for d in dirs:
        if not final and not (d/'result.json').exists():continue
        a,x,s=audit_run(d,stats)
        rows[a['run']]=x
        records[a['run']]=a
        series.extend(s)
    print('VERIFIED',len(records),'trajectories',len(series),'snapshots')
    if not final:return
    assert len(records)==20+extra and len(stats)==22+extra and all(x['State']=='COMPLETED' and x['ExitCode']=='0:0' for x in stats.values())
    assert len(set(x['job'] for x in records.values()))==20+extra
    data=sorted(records.values(),key=lambda x:(x['seed'],x['cal']))
    best=data[0]['run']
    tests={}
    for k in records:
        base='b95' if records[k]['seed']==0 else 'seed1/b95'
        for ref in [base,'history95','pair','b99']:
            if k==ref or (base!='b95' and ref=='b99'):continue
            change=rows[k]-rows[ref]
            tests[f'{k} vs {ref}']=dict(delta=float(change.mean()),ci95=interval(change,32))
    for end in [97,99]:
        x=np.mean([rows[p+f'b{end}']-rows[p+'b95'] for p in ('','seed1/')],axis=0)
        tests[f'mean{end} vs mean95']=dict(delta=float(x.mean()),ci95=interval(x,32))
    if confirm:
        assert best=='search/trial05'
        assert read(ROOT/'seed1/trial05/config.json')['params']==read(ROOT/best/'config.json')['params']
        for ref in ('b95','b99','history95','pair'):
            diffs=[]
            for i,k in enumerate(['search/trial05','seed1/trial05']):
                refkey='seed1/'+ref if i and ref in ('b95','b99') else ref
                change=rows[k]-rows[refkey]
                tests[f'{k} vs {refkey}']=dict(delta=float(change.mean()),ci95=interval(change,32))
                diffs.append(change)
            x=np.mean(diffs,axis=0)
            tests[f'mean_selected vs {ref}']=dict(delta=float(x.mean()),ci95=interval(x,32))
        x=rows['search/trial05']-rows['search/trial04']
        tests['trial05 vs trial04']=dict(delta=float(x.mean()),ci95=interval(x,32))
    gpu=sum(int(x['ElapsedRaw']) for x in stats.values())/3600
    prefix=read(ROOT/'prefix97/config.json')
    flops=2*(prefix['leading']+97*prefix['E'])*(prefix['flops']//prefix['rows'])+sum(x['new_flops'] for x in data)
    if confirm:assert len(series)==4700
    (ROOT/'accounting.psv').write_text(raw)
    with (ROOT/'runs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    with (ROOT/'epochs.csv').open('w') as f:
        w=csv.writer(f)
        w.writerow(['run','seed','epoch','stage','momentum','calibration_nll','validation_nll','weight'])
        w.writerows(series)
    atomic_json(ROOT/'verified.json',dict(selected_seed0=best,results=records,paired=tests,gpu_hours=gpu,training_flops_after_reuse=flops,reference={k:float(rows[k].mean()) for k in ['history95','pair']}))
    print(best,records[best],gpu,flops)
if __name__=='__main__':verify('--final' in sys.argv or '--confirmed' in sys.argv)
