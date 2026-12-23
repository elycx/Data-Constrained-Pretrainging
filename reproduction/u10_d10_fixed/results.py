"""Reconcile Slurm jobs and weights. Select on calibration only."""
from fixed import OUT,ARCHIVE,config,read,atomic_json,Path
import csv,io,sys,subprocess
import numpy as np
from audit import interval

def write_table(name,items):
    tmp=OUT/(name+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=items[0].keys());w.writeheader();w.writerows(items)
    tmp.replace(OUT/name)

def verify(i,job,raw):
    d=OUT/f'trial{i:02d}'
    c=read(d/'config.json')
    assert c==config(c['params'])
    all_data=read(d/'complete.json')
    r=read(d/'result.json')
    assert all_data['config']==c==r['config']
    assert str(raw['JobIDRaw'])==str(r['job']) and raw['JobID']==job
    assert raw['State']=='COMPLETED' and raw['ExitCode']=='0:0'
    log=(OUT/f'slurm-{job}.out').read_text()
    assert 'AUDITED trial' in log and 'succeeded; releasing' in log
    s=all_data['snapshots']
    assert [x['anchor'] for x in s]==list(range(1,181))
    assert [x['role'] for x in s]==c['stages']
    assert all(x['momentum']==.95 and x['updates']==17+21*x['anchor'] for x in s)
    assert r['ids']==[f"{x['role']}-{x['anchor']}" for x in s]
    chk=read(d/'work/restart.json')
    assert chk['snapshots']==chk['update']==180 and chk['row']==c['rows']
    assert (d/'work'/f"restart_{chk['slot']}.pt").stat().st_size>1_000_000_000
    for split,ntok in [('calib',2097152),('val',9998336)]:
        off=0
        for a in s:
            x=a[split]
            assert x['offset']==off and x['tokens']==ntok and len(x['sha256'])==64
            off+=x['bytes']
        assert (d/f'{split}.f32.zst').stat().st_size==off
    w=np.array(r['weights'])
    assert len(w)==180 and w.min()>=0 and abs(w.sum()-1)<1e-9 and r['gap']<=1e-7
    assert (w>1e-10).sum()==sum(r['active'].values())
    rows=np.array(read(d/'rows.json'))
    assert len(rows)==4882 and np.isfinite(rows).all() and abs(rows.mean()-r['validation_nll'])<1e-10
    singles=np.array([x['val']['nll'] for x in s])
    k=int(np.argmin([x['calib']['nll'] for x in s]))
    metrics=dict(trial=i,job=job,raw_job=raw['JobIDRaw'],seed=c['seed'],depth=10,N=c['N'],lr=c['lr'],wd=c['wd'],A=c['A'],y=c['y'],q=c['q'],momentum=.95,beta2=.95,peak_lr=c['peak_lr'],matrix_lr=.08*c['peak_lr'],peak_wd=c['peak_wd'],first=c['first'],decays=c['decays'],steps=s[-1]['updates'],flops=c['flops'],cal=r['calibration_nll'],val=r['validation_nll'],active=int(sum(w>1e-10)),ess=float(1/(w@w)),best_single_epoch=k+1,single_val=float(singles[k]),last_val=float(singles[-1]),jensen_gap=float(w@singles-rows.mean()),decay_mass=r['mass']['decay'],mass_1_60=float(w[:60].sum()),mass_61_120=float(w[60:120].sum()),mass_121_180=float(w[120:].sum()),gap=r['gap'],seconds=int(raw['ElapsedRaw']))
    snapshots=[dict(trial=i,epoch=x['anchor'],role=x['role'],momentum=x['momentum'],updates=x['updates'],cal=x['calib']['nll'],val=x['val']['nll'],weight=float(wi)) for x,wi in zip(s,w)]
    return metrics,rows,snapshots

def report(n):
    jobs={}
    for stage in [1,2,3]:
        f=OUT/f'wave{stage}.json'
        if f.exists():
            v=read(f)
            start={1:1,2:9,3:13}[stage]
            for idx,p in enumerate(v['params'],start):
                assert read(OUT/f'trial{idx:02d}'/'config.json')['params']==p
                jobs[idx]=v['job']
    assert n in (8,12,16) and len(jobs)>=n
    ids=','.join(sorted(set(jobs.values())))
    raw=subprocess.check_output(['sacct','-X','-P','-j',ids,'-o','JobID,JobIDRaw,State,ElapsedRaw,AllocTRES,ExitCode,NodeList,Start,End'],text=True)
    (OUT/'accounting.psv').write_text(raw)
    acct={row['JobID']:row for row in csv.DictReader(io.StringIO(raw),delimiter='|')}
    rows,scores,epochs={},{},[]
    for i in range(1,n+1):
        job=f'{jobs[i]}_{i}'
        scores[i],rows[i],snap=verify(i,job,acct[job])
        epochs.extend(snap)
    ranking=sorted(scores.values(),key=lambda x:x['cal'])
    best=ranking[0]['trial']
    assert len(set((a['lr'],a['wd'],a['A'],a['y']) for a in ranking))==n
    write_table('scores.csv',ranking)
    write_table('epochs.csv',epochs)
    refs={'historical_d9':ARCHIVE.parent/'u10_d9_l140_w61_a85_y40','d9_replay':OUT.parent/'muon_q1/b95'}
    pairs={}
    a=rows[best]
    for name,b in [('reference_run',rows[1]),('runner_up',rows[ranking[1]['trial']])]+[(k,np.array(read(p/'rows.json'))) for k,p in refs.items()]:
        diff=a-b
        pairs[name]=dict(val=float(b.mean()),delta=float(diff.mean()),ci95=interval(diff,32))
    hist=read(ARCHIVE/'result.json')['validation_nll']
    pairs['historical_d10']=dict(val=hist,delta=float(a.mean()-hist),ci95=None,reason='archived validation rows unavailable')
    result=dict(n=n,selected=best,ranked=ranking,selected_minus=pairs,gpu_hours=sum(x['seconds'] for x in ranking)/3600,flops=sum(x['flops'] for x in ranking))
    atomic_json(OUT/f'report{n}.json',result)
    print('verified',n,len(epochs),'snapshots; selected',best)
    for r in ranking:print(r['trial'],r['lr'],r['wd'],r['A'],r['y'],round(r['cal'],7),round(r['val'],7),r['active'],round(r['ess'],2))
    print(pairs)
if __name__=='__main__':report(int(sys.argv[1]))
