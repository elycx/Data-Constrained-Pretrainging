"""Summaries for a fixed historical comparator and two shared-prefix runs."""
import csv, sys
import numpy as np
from train import BASE, ROOT, PRE, read, atomic_json
from audit import interval

def summarize(d):
    r=read(d/'result.json')
    s=read(d/'complete.json')['snapshots']
    w=np.array(r['weights'])
    assert len(s)==len(w)==226 and w.min()>=0 and abs(w.sum()-1)<1e-9 and r['gap']<=1e-7
    assert r['config']['data']==read(BASE/'config.json')['data']
    assert [x['anchor'] for x in s]==list(range(1,227))
    if d!=BASE:
        assert s[:97]==read(PRE/'complete.json')['snapshots']
        assert [x['updates'] for x in s]==[6+21*i for i in range(1,227)]
    val=np.array([x['val']['nll'] for x in s])
    best=int(np.argmin([x['calib']['nll'] for x in s]))
    nll=r['validation_nll']
    return dict(cal=r['calibration_nll'],val=nll,gap=r['gap'],active=int(sum(w>1e-10)),ess=float(1/(w@w)),
                best_cal_epoch=best+1,best_cal_single_val=float(val[best]),last=float(val[-1]),
                weighted_single_val=float(w@val),jensen_gap=float(w@val-nll),gain_vs_single=float(val[best]-nll),
                mass={f'{a}-{b}':float(w[a-1:b].sum()) for a,b in ((1,97),(98,140),(141,183),(184,226))},
                by_stage=r['mass']),s,w

if __name__=='__main__':
    groups={'fixed95':BASE}
    if '--check' not in sys.argv:groups.update(**{k:ROOT/k for k in ("b70","b80","b90","b95")})
    scores,rows,records={},{},[]
    for name,d in groups.items():
        stats,s,w=summarize(d)
        print(name,stats)
        scores[name]=stats
        rows[name]=np.array(read(d/'rows.json'))
        assert rows[name].shape==(4882,) and abs(rows[name].mean()-stats['val'])<1e-9
        for x,mass in zip(s,w):
            records.append([name,x['anchor'],x['role'],x.get('momentum',.95),x['calib']['nll'],x['val']['nll'],mass])
    if '--check' in sys.argv:sys.exit()
    rows['pair']=np.array(read(ROOT.parent/'q1_pair/rows.json'))
    assert abs(rows['pair'].mean()-4.295268)<1e-6
    diffs={}
    for a,b in [(k,r) for k in ('b70','b80','b90') for r in ('fixed95','b95','pair')]+[('b70','b80'),('b80','b90'),('b70','b90'),('b95','fixed95')]:
        delta=rows[a]-rows[b]
        diffs[a+'-'+b]=dict(delta=float(delta.mean()),ci95=interval(delta,32))
    print(diffs)
    atomic_json(ROOT/'comparison.json',dict(metrics=scores,paired_text_only=diffs))
    with (ROOT/'snapshots.csv').open('w') as f:
        out=csv.writer(f)
        out.writerow(['run','epoch','role','momentum','calibration_nll','validation_nll','weight'])
        out.writerows(records)
