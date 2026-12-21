"""Compare each single-path schedule with seed-zero 2+3, including the reused prefix."""
import csv,os
import numpy as np
from period_decay import BASE,BULK,DEST,P,REF,check,configs,engine,read,atomic_json
from audit import interval

def hash_match(a,b):
    return all(a[s]['sha256']==b[s]['sha256'] for s in ('calib','val'))

def write(name,data):
    path=DEST/name
    with path.with_suffix('.tmp').open('w') as handle:
        w=csv.DictWriter(handle,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    path.with_suffix('.tmp').replace(path)


def comparisons(data):
    from collections import defaultdict
    from itertools import combinations
    from statistics import mean
    grouped=defaultdict(dict)
    counts={}
    labels=set()
    for r in list(csv.DictReader((REF.parent/'leaderboard.csv').open()))+[dict(r,**read(DEST/r['key']/'config.json')) for r in data if r['new']]:
        key=tuple(float(r[k]) for k in ('depth','lr','wd','start','seed'))+('new' in r,)
        ab=int(r['n']),int(r['m'])
        assert ab not in grouped[key]
        grouped[key][ab]=float(r['validation_nll'])
        path=(DEST if 'new' in r else REF.parent)/r['key']/'result.json'
        weights=read(path)['weights']
        counts[key,ab]=(len(weights),sum(x>0 for x in weights),sum(x>1e-10 for x in weights))
        assert counts[key,ab][0]==int(r['epochs']) and counts[key,ab][2]==int(r['active'])
        labels.add(ab)
    def fmt(x):
        return '%d+%d'%x
    matrix=[]
    annotated=[]
    diffs=defaultdict(list)
    for (d,l,w,p,s,new),vals in sorted(grouped.items(),key=lambda x:(not x[0][-1],x[0][0],-x[0][1],x[0][4])):
        if len(vals)<2: continue
        row=dict(round='new' if new else 'old',depth=int(d),lr=l,wd=w,start=int(p),seed=int(s),best=fmt(min(vals,key=vals.get)))
        for x in sorted(labels):
            row[fmt(x)]=f'{vals[x]:.6f}' if x in vals else ''
        matrix.append(row)
        annotated.append(dict(row))
        for x in vals:
            total,positive,active=counts[(d,l,w,p,s,new),x]
            annotated[-1][fmt(x)]+=f' ({total}/{positive}/{active})'
        for x,y in combinations(sorted(vals),2):
            diffs[(x,y)].append(vals[y]-vals[x])
    write('matched.csv',matrix)
    write('annotated.csv',annotated)
    write('differences.csv',[dict(before=fmt(a),after=fmt(b),pairs=len(ds),after_better=sum(v<0 for v in ds),
                                 mean_delta=mean(ds),min_delta=min(ds),max_delta=max(ds)) for (a,b),ds in sorted(diffs.items())])

def analyze():
    assert os.environ['SLURM_JOB_ID']
    check()
    pre=read(DEST/'prefix/complete.json')['snapshots']
    chosen=read(DEST/'executed.json')['configs']
    control=DEST/BASE['key'] if BASE['key'] in [c['key'] for c in chosen] else REF
    ref=(pre if control!=REF else [])+read(control/'complete.json')['snapshots']
    baseline=np.asarray(read(control/'rows.json'))
    prev=REF.parent/'d9_l140_w60_p113_n2_m2'
    data=[]
    details=[]
    for folder in [REF,prev]+[DEST/c['key'] for c in chosen]:
        new=folder.parent==DEST
        result=read(folder/'result.json')
        c=read(folder/'config.json')
        group=read(folder/'complete.json')
        assert group['config']==c and result['config']==dict(c,reuse=0)
        assert all(c[k]==BASE[k] for k in BASE if k not in ('n','m','key','wrapper','reuse'))
        if new:
            assert c in chosen
            for key,ss in [('prefix',pre),(folder.name,group['snapshots'])]:
                for split in ('calib','val'):
                    length=0
                    for x in ss:
                        assert length==x[split]['offset']
                        length+=x[split]['bytes']
                    assert (BULK/key/f'{split}.f32.zst').stat().st_size==length
        snaps=(pre if new else [])+group['snapshots']
        roles=[engine.role(c,i) for i in range(1,227)]
        assert [a['role'] for a in snaps]==roles
        assert [a['anchor'] for a in snaps]==list(range(1,227))
        assert result['ids']==[f'{r}-{i}' for i,r in enumerate(roles,1)]
        seq=np.array(read(folder/'rows.json'))
        w=np.array(result['weights'])
        assert len(w)==226 and np.min(w)>=0 and abs(w.sum()-1)<1e-9
        assert result['gap']<=1e-7 and seq.shape==(4882,) and abs(seq.mean()-result['validation_nll'])<1e-9
        change=seq-baseline
        lo,hi=interval(change,32)
        val=np.array([s['val']['nll'] for s in snaps])
        label=f"{c['n']}+{c['m']}"
        same=sum(hash_match(a,b) for a,b in zip(snaps[:P],ref[:P],strict=True))
        row=dict(pattern=label,new=new,key=folder.name,calibration_nll=result['calibration_nll'],
                 validation_nll=seq.mean(),delta_23=change.mean(),lo=lo,hi=hi,
                 decay_count=roles.count('decay'),stable_count=roles.count('stable'),
                 fitted=len(w),positive=int((w>0).sum()),active=int((w>1e-10).sum()),
                 tiny_mass=w[w<=1e-10].sum(),weighted_member_nll=w@val,gain=w@val-seq.mean(),
                 effective_count=1/(w@w),matching_prefix_hashes=same,job=result['job'])
        for kind in ['prefix','decay','stable']:
            index=np.asarray(roles)==kind
            mass=w[index].sum()
            assert abs(mass-result['mass'][kind])<1e-9
            row[kind+'_mass']=mass
        data.append(row)
        for i,s in enumerate(snaps):
            details.append(dict(pattern=label,new=new,anchor=i+1,role=roles[i],weight=w[i],
                    calibration_nll=s['calib']['nll'],validation_nll=val[i],matches_23=hash_match(s,ref[i])))
    data.sort(key=lambda x:x['calibration_nll'])
    comparisons(data)
    write('scores.csv',data)
    write('snapshot_weights.csv',details)
    print('pattern,calibration,validation,delta_23,active,prefix_matches')
    for r in data:
        print(*(r[k] for k in ('pattern','calibration_nll','validation_nll','delta_23','active','matching_prefix_hashes')))
    print('DONE',len(data),len(details))

if __name__=='__main__':
    analyze()
