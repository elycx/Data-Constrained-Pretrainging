"""Verify full state continuation, warmup trace, prediction packs and calibration."""
from zero2377 import D,REF,P,B,OUT,config,read,atomic_json
from audit import interval
import numpy as np
import csv,io,subprocess
def report():
    c=config()
    new=read(D/'complete.json')
    prev=read(REF/'complete.json')
    assert c==read(D/'config.json')==new['config']
    assert new['snapshots'][:113]==prev['snapshots'][:113]
    assert c['stages']==prev['config']['stages']
    assert read(B/'complete.json')['config']==c['parts'][1]
    p=c['parts'][1]
    old=prev['config']['parts'][1]
    assert {k for k,v in p.items() if old.get(k)!=v}=={'key','trainer','driver','checkpoint','muon_override_step','muon_override_value','initial_adam_step'}
    a=read(B/'boundary.json')
    assert a['initial_adam_step']==2376 and a['optimizer_states']==13 and a['data_seed']==1
    assert len(a['steps'])==201
    for i,t in enumerate(a['steps'],1):
        assert t['local']==i and t['global_step']==2376+i and abs(t['muon']-(0 if i==1 else .95))<1e-7
        assert t['lr_fraction']==min(1,i/200)
    chk=read(B/'work/restart.json')
    assert chk['update']==chk['snapshots']==113 and chk['row']==552384
    assert (B/'work'/f"restart_{chk['slot']}.pt").stat().st_size>10**9 and (B/'last.pt').stat().st_size>10**8
    job=read(D/'result.json')['job']
    raw=subprocess.check_output(['sacct','-X','-P','-j',job,'-o','JobID,State,ExitCode,ElapsedRaw,AllocTRES,NodeList'],text=True)
    info=next(row for row in csv.DictReader(io.StringIO(raw),delimiter='|') if row['JobID']==job)
    assert info['State']=='COMPLETED' and info['ExitCode']=='0:0'
    (D/'accounting.psv').write_text(raw)
    log=(D/f'slurm-{job}.out').read_text()
    assert all(x in log for x in ['COMPLETE STATE VERIFIED 113 13 1','STEP AUDIT','ZERO VERIFIED','succeeded; releasing'])
    rows={};scores={};epochs=[]
    for key,path,z in [('zero2377',D,new),('reset',REF,prev)]:
        s=z['snapshots']
        r=read(path/'result.json')
        w=np.asarray(r['weights'])
        assert len(s)==len(w)==226 and w.min()>=0 and abs(w.sum()-1)<1e-9 and r['gap']<=1e-7
        assert r['config']==z['config'] and [x['role'] for x in s]==c['stages']
        assert r['ids']==[f"{x['role']}-{x['anchor']}" for x in s]
        for part,loc,seq in [(1,P,s[:113]),(2,path/'part2',s[113:])]:
            for split,nt in [('calib',2097152),('val',9998336)]:
                off=0
                for j,v in enumerate(seq,1):
                    assert v['part']==part and v['seed']==part-1 and v['momentum']==.95
                    assert v['anchor']==j+(part-1)*113 and v['local_updates']==3+21*j
                    if part==2 and key=='zero2377':assert v['adam_step']==2376+v['local_updates']
                    k=v[split]
                    assert k['offset']==off and k['tokens']==nt and len(k['sha256'])==64
                    off+=k['bytes']
                assert (loc/f'{split}.f32.zst').stat().st_size==off
        rows[key]=np.array(read(path/'rows.json'))
        assert rows[key].shape==(4882,) and abs(rows[key].mean()-r['validation_nll'])<1e-9
        singles=np.array([x['val']['nll'] for x in s])
        best=int(np.argmin([x['calib']['nll'] for x in s]))
        metrics=dict(name=key,job=r['job'],cal=r['calibration_nll'],val=r['validation_nll'],active=int(sum(w>1e-10)),ess=float(1/(w@w)),mass1=float(w[:113].sum()),mass2=float(w[113:].sum()),active1=int(sum(w[:113]>1e-10)),active2=int(sum(w[113:]>1e-10)),decay_mass=r['mass']['decay'],best_cal_epoch=best+1,single_val=float(singles[best]),val114=float(singles[113]),last=float(singles[-1]),weighted_single=float(w@singles),gain=float(w@singles-rows[key].mean()),flops=c['flops'],updates=c['updates'])
        scores[key]=metrics
        print(metrics)
        for x,wi in zip(s,w):
            epochs.append(dict(name=key,epoch=x['anchor'],part=x['part'],role=x['role'],step=x['local_updates']+2376*(x['part']-1),adam_step=x.get('adam_step',x['local_updates']),cal=x['calib']['nll'],val=x['val']['nll'],weight=float(wi)))
    pairs={}
    for k,ref in [('reset',rows['reset']),('pair',read(OUT.parent/'q1_pair/rows.json')),('zero3388',read(OUT.parent/'muon_q1/prev_grid/zero3388/rows.json'))]:
        diff=rows['zero2377']-np.asarray(ref)
        pairs[k]=dict(ref=float(np.mean(ref)),delta=float(diff.mean()),ci95=interval(diff,32))
    print(pairs)
    for key,items in [('scores',list(scores.values())),('epochs',epochs),('warmup',a['steps'])]:
        with (D/(key+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=items[0].keys())
            writer.writeheader();writer.writerows(items)
    atomic_json(D/'comparison.json',dict(metrics=scores,zero2377_minus=pairs))
if __name__=='__main__':report()
