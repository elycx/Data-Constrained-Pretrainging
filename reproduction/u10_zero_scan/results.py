"""Inspect calibration scores between waves, then audit the full sweep on completion."""
from scan import OUT,REF,read,atomic_json,path,config,verify,spec
from audit import interval
import numpy as np
import csv,subprocess,sys,io
def table(f,entries):
    tmp=OUT/(f+'.tmp')
    with tmp.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=entries[0].keys());w.writeheader();w.writerows(entries)
    tmp.replace(OUT/f)
def report(n,full=False):
    jobs={}
    for f in sorted(OUT.glob('wave[0-9].json')):
        info=read(f)
        for it in info['items']:
            i=it['trial']
            if i>n:continue
            assert it==spec(i)
            jobs[i]=info['job']
    assert len(jobs)==n
    raw=subprocess.check_output(['sacct','-X','-P','-j',','.join(sorted(set(jobs.values()))),'-o','JobID,JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,NodeList,Start,End'],text=True)
    records={a['JobID']:a for a in csv.DictReader(io.StringIO(raw),delimiter='|')}
    summary=[];curves=[];rows={};seconds=0
    for i in range(n+1):
        p=path(i) if i else REF
        r=read(p/'result.json')
        rec=read(p/'complete.json')
        s=rec['snapshots']
        c=rec['config']
        assert r['config']==c==read(p/'config.json')
        if i:
            run=spec(i)
            assert c==config(run)
            verify(c,p,s)
            job=f'{jobs[i]}_{i}'
            acct=records[job]
            assert acct['JobIDRaw']==r['job'] and acct['State']=='COMPLETED' and acct['ExitCode']=='0:0'
            seconds+=int(acct['ElapsedRaw'])
            log=(OUT/f'slurm-{job}.out').read_text()
            assert all(x in log for x in ['RESTORED AND VERIFIED','INTACT','ZERO VERIFIED','SCAN AUDITED','succeeded; releasing'])
            assert read(p/'work/restart.json')['row']==c['rows']
            steps=c['zero_steps'];events=c['events']
            for e,k in events:
                if e>c['shared']:assert str(6+(e-1)*21+k) in log
        else:
            run={'purpose':'original','source':[0,161]}
            job='169253_2';steps=[3388];events=[[162,1]]
            assert abs(r['validation_nll']-4.286518993016859)<1e-10
        assert [x['role'] for x in s]==c['stages']
        assert all(v['momentum']==(.95 if j<=97 else .98) for j,v in enumerate(s,1))
        w=np.array(r['weights'])
        assert len(w)==226 and min(w)>=0 and abs(w.sum()-1)<1e-9 and r['gap']<=1e-7
        assert r['ids']==[f"{x['role']}-{x['anchor']}" for x in s]
        a=dict(trial=i,job=job,purpose=run['purpose'],source_trial=run['source'][0],shared=c['shared'],count=len(events),
            events=' + '.join(f'{e}.{k:02d}' for e,k in events),steps='+'.join(map(str,steps)),stages='+'.join(c['stages'][e-1] for e,k in events),cal=r['calibration_nll'])
        if full:
            rows[i]=np.array(read(p/'rows.json'))
            assert rows[i].shape==(4882,) and abs(rows[i].mean()-r['validation_nll'])<1e-9
            v=np.array([x['val']['nll'] for x in s])
            best=int(np.argmin([x['calib']['nll'] for x in s]))
            a.update(val=r['validation_nll'],delta_orig=float((rows[i]-rows[0]).mean()),active=int((w>1e-10).sum()),ess=float(1/(w@w)),best_epoch=best+1,single_val=float(v[best]),last_val=float(v[-1]),weighted_single=float(w@v),gain=float(w@v-rows[i].mean()),decay_mass=r['mass']['decay'],mass_1_97=float(w[:97].sum()),mass_98_161=float(w[97:161].sum()),mass_162_226=float(w[161:].sum()),flops=c['flops'])
            for x,wi in zip(s,w):
                e=x['anchor']
                curves.append(dict(trial=i,epoch=e,role=x['role'],base_mu=x['momentum'],zero_within_epoch='+'.join(str(j) for a0,j in events if a0==e),cal=x['calib']['nll'],val=x['val']['nll'],weight=wi))
        summary.append(a)
    rank=sorted(summary,key=lambda x:x['cal'])
    best=[next(row for row in rank if row['count']==k and row['purpose'] in ['search','original']) for k in (1,2) if any(row['count']==k for row in rank)]
    out=dict(n=n,rank=rank,selected=best,gpu_hours=seconds/3600)
    if full:
        (OUT/'accounting.psv').write_text(raw)
        table('scores.csv',rank);table('epochs.csv',curves)
        pairs={}
        for row in best:
            for j in set([0]+[b['trial'] for b in best]):
                i=row['trial']
                if i!=j:
                    d=rows[i]-rows[j]
                    pairs[f'{i}-{j}']=dict(delta=float(d.mean()),ci95=interval(d,32))
        out['pairs']=pairs
        atomic_json(OUT/'results.json',out)
        print('PAIRED',pairs,'GPU h',seconds/3600)
    else:
        table(f'calibration{n}.csv',rank)
        atomic_json(OUT/f'calibration{n}.json',out)
    print('selected by calibration',[(r['trial'],r['events']) for r in best])
    for r in rank:print(r['trial'],r['events'],r['stages'],round(r['cal'],7),*(round(r[k],6) for k in ['val','ess','single_val'] if k in r))
if __name__=='__main__':report(int(sys.argv[1]),'full' in sys.argv)
