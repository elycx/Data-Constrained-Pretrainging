"""Reconcile serial runs, checkpoints, probability weights and paired held-out scores."""
import csv,io,subprocess
import numpy as np
from audit import interval
from serial import plan,read,atomic_json,OUT,PAIR
raw=subprocess.check_output(['sacct','-X','-P','-j','169274','-o','JobID,JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,NodeList'],text=True)
acct={a['JobID']:a for a in csv.DictReader(io.StringIO(raw),delimiter='|')}
(OUT/'accounting.psv').write_text(raw)
summary={}; epochs=[]; rows={}
for i in (1,2):
    c=plan(i)
    job=f'169274_{i}'
    k=c['key']
    d=OUT/k
    rec=acct[job]
    assert rec['State']=='COMPLETED' and rec['ExitCode']=='0:0'
    log=(OUT/f'slurm-{job}.out').read_text()
    assert all(x in log for x in ['SERIAL VERIFIED','succeeded; releasing','WEIGHTS ONLY','FIRST SEGMENT 0 0','FIRST SEGMENT 1 '])
    assert log.count('STAGE AUDITED')>=2
    r=read(d/'result.json')
    a=read(d/'complete.json')
    assert c==a['config']==r['config']==read(d/'config.json')
    assert rec['JobIDRaw']==r['job']
    s=a['snapshots']
    assert len(s)==226 and [x['role'] for x in s]==c['stages']
    assert r['ids']==[f"{x['role']}-{x['anchor']}" for x in s]
    w=np.array(r['weights'])
    assert len(w)==226 and abs(w.sum()-1)<1e-9 and w.min()>=0 and r['gap']<=1e-7
    m=c['reset_after']
    for b,p in enumerate(c['parts'],1):
        part=d/f'part{b}'
        piece=read(part/'complete.json')
        meta=piece['config']
        if b==2:
            boundary=read(part/'boundary.json')
            assert boundary['optimizer_states']==0 and boundary['data_seed']==1
            assert boundary['row']==p['row_offset'] and boundary['weights']==meta['initial_sha256']
            assert dict(p,initial_sha256=meta['initial_sha256'])==meta
        else:assert p==meta
        chk=read(part/'work/restart.json')
        assert chk['update']==p['epochs'] and chk['row']==p['rows']+p['row_offset']
        assert (part/'work'/f"restart_{chk['slot']}.pt").stat().st_size>10**9
        assert (part/'last.pt').stat().st_size>10**8
        seq=piece['snapshots']
        assert len(seq)==p['epochs'] and seq[-1]['local_updates']==p['updates']
        for j,x in enumerate(seq,1):
            n=j if b==1 else m+j
            assert x['momentum']==.95 and x['anchor']==j and x['seed']==b-1
            assert dict(x,part=b,anchor=n)==s[n-1]
            epochs.append(dict(name=k,epoch=n,part=b,local_epoch=j,stage=x['role'],mu=x['momentum'],
                updates=x['local_updates']+(0 if b==1 else c['parts'][0]['updates']),local_updates=x['local_updates'],
                cal=x['calib']['nll'],val=x['val']['nll'],weight=float(w[n-1])))
        for split,ntok in [('calib',2097152),('val',9998336)]:
            off=0
            for x in seq:
                info=x[split]
                assert info['tokens']==ntok and info['offset']==off and len(info['sha256'])==64
                off+=info['bytes']
            assert (part/f'{split}.f32.zst').stat().st_size==off
    rows[k]=np.array(read(d/'rows.json'))
    assert rows[k].shape==(4882,) and abs(rows[k].mean()-r['validation_nll'])<1e-9
    singles=np.array([v['val']['nll'] for v in s])
    best=int(np.argmin([v['calib']['nll'] for v in s]))
    summary[k]=dict(name=k,job=job,cal=r['calibration_nll'],val=r['validation_nll'],active=int(sum(w>1e-10)),
        ess=float(1/(w@w)),best_cal_epoch=best+1,single_val=float(singles[best]),first_end=float(singles[m-1]),
        second_start=float(singles[m]),last=float(singles[-1]),weighted_single=float(w@singles),gain=float(w@singles-rows[k].mean()),
        mass1=float(w[:m].sum()),mass2=float(w[m:].sum()),active1=int(sum(w[:m]>1e-10)),active2=int(sum(w[m:]>1e-10)),
        decay_mass=r['mass']['decay'],decays=c['stages'].count('decay'),steps=c['updates'],flops=c['flops'])
    print(summary[k])
for k,p in [('pair',PAIR),('long',OUT.parent/'q1_joint/u10_d9_l140_w61_a85_y40'),('s97_d98',OUT.parent/'muon_q1/prev_grid/s97_d98')]:
    rows[k]=np.array(read(p/'rows.json'))
pairs={}
for k in summary:
    for ref in rows:
        if ref==k:continue
        diff=rows[k]-rows[ref]
        pairs[k+' - '+ref]=dict(ref=float(rows[ref].mean()),delta=float(diff.mean()),ci95=interval(diff,32))
for f,records in [('scores',list(summary.values())),('epochs',epochs)]:
    with (OUT/(f+'.csv')).open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=records[0].keys())
        w.writeheader();w.writerows(records)
atomic_json(OUT/'comparison.json',dict(metrics=summary,paired=pairs))
print(pairs)
