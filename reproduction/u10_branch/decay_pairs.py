"""Paired descriptive comparisons over small saved decay-only manifests."""
import csv,json,statistics as st
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]/'outputs'
D=ROOT/'u10_frequency/decay_counts'
def write(name,rows):
    p=D/(name+'.csv')
    with p.with_suffix('.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    p.with_suffix('.tmp').replace(p)
def stats(label,rr):
    x=[r['delta'] for r in rr]
    return dict(group=label,n=len(x),second_wins=sum(i<0 for i in x),mean=st.mean(x),median=st.median(x),min=min(x),max=max(x),
                second_cal_wins=sum(r['cal_delta']<0 for r in rr),second_weight_larger=sum(r['w2']>r['w1'] for r in rr))
def make():
    groups=defaultdict(dict)
    with (D/'all_snapshots.csv').open() as f:
        for r in csv.DictReader(f):
            assert r['role']=='decay'
            groups[r['trajectory']][int(r['anchor'])]=r
    src=json.loads((D/'sources.json').read_text())
    seen=set();table=[];pairs=[];summary=[]
    for name,g in groups.items():
        result=json.loads((ROOT/src[name]['parts'][-1]/'result.json').read_text())
        w=result['weights']
        assert len(w)==226 and all(result['ids'][i-1]==f'decay-{i}' for i in g)
        singles=[];first=[];second=[];rr=[]
        for i,r in g.items():
            if i-1 in g:continue
            n=1
            while i+n in g:n+=1
            if n==1:
                if i<226:singles.append(i)
                continue
            first.append(i);second.append(i+1)
            for offset in range(n-1):
                j=i+offset
                p,q=g[j],g[j+1]
                key=(p['sha256'],q['sha256'])
                v1=float(p['validation_nll']);v2=float(q['validation_nll'])
                pair=dict(trajectory=name,first=j,second=j+1,position=offset+1,run_length=n,
                    completed=i+n<=226,v1=v1,v2=v2,delta=v2-v1,cal_delta=float(q['calibration_nll'])-float(p['calibration_nll']),
                    w1=w[j-1],w2=w[j],unique_pair=key not in seen)
                seen.add(key);pairs.append(pair)
                if not offset:rr.append(pair)
        summary.append(stats(name,rr))
        mass=lambda ids:sum(w[i-1] for i in ids)
        table.append(dict(trajectory=name,isolated=len(singles),isolated_active=sum(w[i-1]>1e-10 for i in singles),
            mass_isolated=mass(singles),paired=len(first),mass_first=mass(first),mass_second=mass(second),
            terminal_single=int(226 in g and 225 not in g)))
    unique=[r for r in pairs if r['unique_pair']]
    heads=[r for r in unique if r['position']==1]
    for name,rr in [('all_adjacent',unique),('first_two',heads),
        ('completed_exactly_two',[r for r in heads if r['run_length']==2 and r['completed']]),
        ('linear',[r for r in heads if r['trajectory'].startswith('y')]),
        ('periodic',[r for r in heads if not r['trajectory'].startswith('y')])]:
        summary.append(stats(name,rr))
    write('pairs',pairs);write('pair_summary',summary);write('position_mass',table)
    for row in summary[-5:]:print(row)
    for row in table:
        if row['trajectory'].startswith('y') or row['trajectory']=='middle_stable':print(row)
if __name__=='__main__':make()
