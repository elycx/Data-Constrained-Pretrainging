"""Validate the run at optimizer-step granularity before comparing its ensemble."""
from alt50_epoch import BASE,OUT,plan,read,atomic_json
from audit import interval
import numpy as np
import csv,io,subprocess,math
def report():
    c=plan()
    r=read(OUT/'result.json')
    snapshots=read(OUT/'complete.json')
    assert c==r['config']==snapshots['config']==read(OUT/'config.json')
    s=snapshots['snapshots']
    tr=read(OUT/'step_trace.json')
    job=r['job']
    raw=subprocess.check_output(['sacct','-X','-P','-j',job,'-o','JobID,State,ElapsedRaw,ExitCode,AllocTRES,NodeList'],text=True)
    info=next(row for row in csv.DictReader(io.StringIO(raw),delimiter='|') if row['JobID']==job)
    assert info['State']=='COMPLETED' and info['ExitCode']=='0:0'
    (OUT/'accounting.psv').write_text(raw)
    log=(OUT/f'slurm-{job}.out').read_text()
    assert all(e in log for e in ('JOIN STATE VERIFIED 2477 13 1','EPOCH50 VERIFIED','succeeded; releasing'))
    pointer=read(OUT/'work/restart.json')
    assert pointer['update']==pointer['snapshots']==225 and pointer['row']==c['rows']
    assert (BASE/'join.pt').stat().st_size>10**9 and (OUT/'work'/f"restart_{pointer['slot']}.pt").stat().st_size>10**9
    assert len(tr)==4752 and [t['update'] for t in tr if t['muon']==0.]==list(range(2477,2506))
    assert [t['part'] for t in tr]==[1]*2476+[2]*2276
    assert len(s)==225 and [v['anchor'] for v in s]==list(range(1,226))
    assert [v['part'] for v in s]==[1]*117+[2]*108
    assert [v['role'] for v in s]==c['stages']
    assert r['ids']==[f"{x['role']}-{x['anchor']}" for x in s]
    j=0
    for seg in c['segments']:
        a,b=seg['begin'],seg['end']
        for end in [min(b,first+240) for first in range(a,b,240)]:
            t=tr[j];j+=1
            assert (t['update'],t['part'],t['role'])==(j,seg['seed']+1,seg['role'])
            assert abs(t['muon']-(0. if 2477<=j<=2505 else seg['mu']))<1e-7
            if seg['role']=='decay':
                progress=(end-a-240)/(b-a-240)
                lr,wd=1-.92*progress,.70+.30*progress
            else:
                lr=min(j/200.,1.)
                wd=.85*lr
            assert abs(lr-t['lr_fraction'])<1e-10 and abs(wd-t['wd_fraction'])<1e-10
        assert j==seg['steps']
        if seg['anchor']:
            snap=s[seg['anchor']-1]
            assert snap['momentum']==seg['mu'] and snap['updates']==j and snap['rows']==seg['rows']
    assert j==c['updates']==4752
    prior=read(BASE/'complete.json')['snapshots']
    assert s[:117]==prior[:117] and tr[:2476]==read(BASE/'step_trace.json')[:2476]
    assert all((v['updates'],v['rows'])==(w['updates'],w['rows']) for v,w in zip(s,prior,strict=True))
    assert s[117]['updates']==2505 and s[118]['updates']==2526
    assert [v['role'] for v in s[117:]]==['stable','decay']*54
    assert all(abs(t['muon']-.97)<1e-7 for t in tr[2505:])
    assert [t['role'] for t in tr[2476:]]==['stable']*8+(['stable']*21+['decay']*21)*54
    for split,size in [('calib',2097152),('val',9998336)]:
        off=0
        for v in s[117:]:
            z=v[split]
            assert z['tokens']==size and z['offset']==off and len(z['sha256'])==64
            off+=z['bytes']
        assert (OUT/f'{split}.f32.zst').stat().st_size==off
    w=np.array(r['weights'])
    assert len(w)==225 and min(w)>=0 and abs(w.sum()-1)<1e-9 and r['gap']<=1e-7
    a=np.array(read(OUT/'rows.json'))
    assert a.shape==(4882,) and abs(a.mean()-r['validation_nll'])<1e-10
    best=int(np.argmin([x['calib']['nll'] for x in s]))
    singles=np.array([x['val']['nll'] for x in s])
    summary=dict(cal=r['calibration_nll'],val=r['validation_nll'],active=int(sum(w>1e-10)),ess=float(1/(w@w)),
        active1=int(sum(w[:117]>1e-10)),active2=int(sum(w[117:]>1e-10)),mass1=float(w[:117].sum()),mass2=float(w[117:].sum()),
        decay_mass=r['mass']['decay'],best_cal_epoch=best+1,single_val=float(singles[best]),last=float(singles[-1]),
        weighted_single=float(w@singles),gain=float(w@singles-a.mean()),end1=float(singles[116]),start2=float(singles[117]),
        flops=c['flops'],updates=c['updates'],job=job)
    pairs={}
    for name in ('serial97_alt50','serial97','serial95/zero2377','serial95/full113','q1_pair','muon_q1/b97','zero_scan/trial30'):
        ref=np.asarray(read(OUT.parent/name/'rows.json'))
        diff=a-ref
        pairs[name]=dict(ref=float(ref.mean()),delta=float(diff.mean()),ci95=interval(diff,32))
    epochs=[dict(epoch=x['anchor'],part=x['part'],role=x['role'],muon=x['momentum'],update=x['updates'],
            cal=x['calib']['nll'],val=x['val']['nll'],weight=float(wi)) for x,wi in zip(s,w)]
    for f,items in [('epochs',epochs),('steps',tr),('score',[summary])]:
        with (OUT/(f+'.csv')).open('w',newline='') as h:
            wr=csv.DictWriter(h,fieldnames=items[0].keys())
            wr.writeheader();wr.writerows(items)
    atomic_json(OUT/'comparison.json',dict(metrics=summary,paired=pairs))
    print(summary)
    print(pairs)
if __name__=='__main__':report()
