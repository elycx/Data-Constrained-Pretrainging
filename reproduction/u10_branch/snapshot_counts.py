"""Matched D9 schedule comparison. No ensemble weights enter the target."""
import os, csv, json, hashlib, itertools, sys
from pathlib import Path
from collections import defaultdict
import numpy as np

OUT=Path(__file__).resolve().parents[1]/'outputs'
FREQ=OUT/'u10_frequency'
DEST=FREQ/'decay_counts'
def read(p):return json.loads(p.read_text())
def write(name,rows):
    if not rows:return
    path=DEST/(name+'.csv')
    with path.with_suffix('.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    path.with_suffix('.tmp').replace(path)
def dump(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)

def paths():
    for y in range(5):
        p=FREQ/f'y{y}_d9_l140_w60_s0'
        if (p/'result.json').exists():yield f'y0.{y}',[p]
    for kind in ('2h','decay','starts'):
        base=OUT/('u10_periodic_'+kind)
        for p in sorted(base.glob('d9_l140_w60_*')):
            if not (p/'result.json').exists():continue
            dirs=[] if kind=='2h' else [base/'prefix']
            yield kind+'_'+p.name.split('_w60_')[1],dirs+[p]
    mid=base/'middle_stable'
    for arm in ('control','stable'):
        yield 'middle_'+arm,[base/'prefix',mid/'common',mid/arm]

def collect():
    ref=read(FREQ/'y2_d9_l140_w60_s0/config.json')
    rows=[];unique={};sources={}
    for name,parts in paths():
        seq=[]
        for p in parts:
            d=read(p/'complete.json');c=d['config']
            for k in ('N','depth','lr','wd','peak_lr','peak_wd','seed','plan','leading'):
                if k=='leading' and k not in c:continue
                assert c[k]==ref[k],(p,k)
            seq+=d['snapshots']
        assert c['flops']==ref['flops'] and [r['anchor'] for r in seq]==list(range(1,227))
        assert [r['role']+'-'+str(r['anchor']) for r in seq]==read(parts[-1]/'result.json')['ids']
        assert all(s['role'] in ('decay','stable','prefix') for s in seq)
        ds=''.join('D' if r['role']=='decay' else 'S' for r in seq[10:])
        group=hashlib.sha256(ds.encode()).hexdigest()[:12]
        sources[name]=dict(parts=[str(p.relative_to(OUT)) for p in parts],schedule=group,decays=ds.count('D'))
        a=b=0
        for s in seq:
            i=s['anchor']
            assert (s['val']['tokens'],s['calib']['tokens'])==(9998336,2097152)
            role='warmup' if i<=10 else ('decay' if s['role']=='decay' else 'stable')
            if role=='warmup':continue
            if role=='stable':
                b+=1
                continue
            assert role=='decay'
            h=ds[:i-11]
            key=s['val']['sha256']
            r=dict(trajectory=name,schedule=group,anchor=i,a=a,b=b,role=role,
                 a_end=a+int(role=='decay'),b_end=b+int(role=='stable'),
                 b_with_warmup=i-1-a,previous=h[-1:] or '-',last5_D=h[-5:].count('D'),
                 last20_D=h[-20:].count('D'),history=h,validation_nll=s['val']['nll'],
                 calibration_nll=s['calib']['nll'],job=s['job'],sha256=key,first_occurrence=key not in unique)
            assert a+b==max(0,i-11)
            if key in unique:
                assert all(r[k]==unique[key][k] for k in ('anchor','a','b','role','history','validation_nll'))
            else:unique[key]=r
            rows.append(r)
            a,b=r['a_end'],r['b_end']
    write('all_snapshots',rows)
    write('unique',list(unique.values()))
    dump(DEST/'sources.json',sources)
    return list(unique.values()),rows

def collisions(rows):
    out={};examples=[]
    groups=defaultdict(list)
    for r in rows:groups[r['a'],r['b']].append(r)
    for kind in ('different_history','repeat'):
        gaps=[]
        for (a,b),g in groups.items():
            valid=[(abs(r['validation_nll']-s['validation_nll']),r,s) for r,s in itertools.combinations(g,2)
                if (r['history']==s['history'])==(kind=='repeat')]
            if not valid:continue
            gap,r,s=max(valid,key=lambda v:v[0])
            gaps.append(gap)
            examples.append(dict(kind=kind,a=a,b=b,anchor=r['anchor'],gap=gap,run1=r['trajectory'],
                v1=r['validation_nll'],history1=r['history'],run2=s['trajectory'],v2=s['validation_nll'],history2=s['history']))
        if gaps:out[kind]=dict(groups=len(gaps),median=float(np.median(gaps)),maximum=max(gaps),
            p90=float(np.quantile(gaps,.9)),above02=sum(x>.02 for x in gaps))
    write('collisions',sorted(examples,key=lambda r:-r['gap']))
    return out

# t includes the ten warmup-containing anchors. u/v describe the history only.
def features(rows,kind):
    u=np.array([r['a'] for r in rows])/100.
    v=np.array([r['b'] for r in rows])/100.
    t=(v+.11 if kind=='b_only' else u+v+.11)
    terms={'1':np.ones_like(t),'1/t':1/t,'t':t,'t^2':t*t}
    if kind=='compact':
        terms.pop('t^2');terms['u']=u
    elif kind not in ('time','b_only'):
        terms.update({'u':u,'u/t':u/t,'u*t':u*t,'u^2':u*u})
    if kind=='recent':
        terms['prevD']=np.array([int(r['previous']=='D') for r in rows])
        for n in (5,20):terms['D'+str(n)]=np.array([r[f'last{n}_D'] for r in rows])/n
    return np.stack(list(terms.values()),axis=1),list(terms)
def metrics(y,p):
    error=y-p
    return dict(n=len(y),mae=float(np.abs(error).mean()),rmse=float(np.sqrt(np.mean(error**2))),
                r2=float(1-np.sum(error**2)/np.sum((y-y.mean())**2)),p90=float(np.quantile(abs(error),.9)))
def analyse(rows):
    # Select exactly one fold per schedule, including any replay of that same schedule.
    # Any shared prefix is represented once, never in both train and test.
    develop=[r for r in rows if r['trajectory'] not in ('y0.3','y0.4')]
    weights={};scores=[];predictions=[]
    scope='decay'
    rr=rows
    y=np.array([r['validation_nll'] for r in rr])
    idx=np.array([r['schedule'] for r in rr])
    names=np.array([r['trajectory'] for r in rr])
    keep=~np.isin(names,['y0.3','y0.4'])
    pred={}
    for kind in ('time','b_only','compact','counts','recent'):
        X,terms=features(rr,kind)
        p=np.zeros(len(y))
        for g in sorted(set(idx[keep])):
            tr=keep&(idx!=g);te=keep&(idx==g)
            p[te]=X[te]@np.linalg.lstsq(X[tr],y[tr],rcond=None)[0]
        beta=np.linalg.lstsq(X[keep],y[keep],rcond=None)[0]
        p[~keep]=X[~keep]@beta
        pred[kind]=p
        weights[scope+'_'+kind]=dict(zip(terms,beta.tolist()))
        late=np.array([r['anchor']>=55 for r in rr])
        for section,mask in [('held_schedule',keep),('from55',keep&late),('new55',(~keep)&late),('held_ramp',keep&np.char.startswith(names,'y0.')),
                 ('y0.3',names=='y0.3'),('y0.4',names=='y0.4'),('new',~keep)]:
            if mask.sum()>1:scores.append(dict(scope=scope,kind=kind,section=section,**metrics(y[mask],p[mask])))
    checks=[]
    for g in sorted(set(idx[keep])):
        m=idx==g
        checks.append(dict(schedule=g,runs=' '.join(sorted(set(names[m]))),n=int(sum(m)),
            **{k:metrics(y[m],v[m])['mae'] for k,v in pred.items()}))
    write('schedule_mae',checks)
    for i,r in enumerate(rr):
        predictions.append(dict(trajectory=r['trajectory'],anchor=r['anchor'],a=r['a'],b=r['b'],role=scope,
            actual=y[i],**{k:v[i] for k,v in pred.items()}))
    path=DEST/'model.json'
    if path.exists():
        prior=read(path)
        assert all(np.allclose(list(w.values()),list(weights[k].values()),rtol=0,atol=1e-11) for k,w in prior.items())
        if set(prior)!=set(weights):
            assert len(rows)==len(develop)
            dump(path,weights)
    else:dump(path,weights)
    # Freeze all inputs and predictions before collecting either additional run.
    forecast=[]
    for y in (3,4):
        with (FREQ/f'schedule_d9_y{y}.csv').open() as f: schedule=list(csv.DictReader(f))
        h=''
        for row in schedule[10:]:
            if row['role']=='stable':
                h+='S'
                continue
            r=dict(trajectory=f'y0.{y}',anchor=int(row['anchor']),role=row['role'],a=h.count('D'),b=h.count('S'),
                   previous=h[-1:] or '-',last5_D=h[-5:].count('D'),last20_D=h[-20:].count('D'))
            for kind in ('time','b_only','counts','compact','recent'):
                X,keys=features([r],kind)
                beta=weights[r['role']+'_'+kind]
                r[kind]=float(X[0]@np.array([beta[k] for k in keys]))
            forecast.append(r);h+='D' if r['role']=='decay' else 'S'
    assert len(forecast)==141
    with (FREQ/'snapshot_counts/forecast.csv').open() as f:
        old=[r for r in csv.DictReader(f) if r['role']=='decay']
    for r,prev in zip(forecast,old,strict=True):
        assert all(abs(r[k]-float(prev[k]))<1e-10 for k in ('a','b','time','compact','counts','recent'))
    if not (DEST/'forecast.csv').exists() or 'b_only' not in (DEST/'forecast.csv').open().readline():
        assert len(rows)==len(develop)
        write('forecast',forecast)
    with (DEST/'forecast.csv').open() as f:
        locked={(r['trajectory'],int(r['anchor'])):r for r in csv.DictReader(f)}
    for r in predictions:
        if r['trajectory'] not in ('y0.3','y0.4'): continue
        prev=locked[r['trajectory'],r['anchor']]
        assert abs(r['b_only']-float(prev['b_only']))<1e-10
        assert all(abs(r[k]-float(prev[k]))<1e-10 for k in ('a','b','time','compact','counts','recent'))
        assert r['role']==prev['role']
    write('predictions',predictions)
    write('metrics',scores)
    return len(develop),scores

if __name__=='__main__':
    assert os.environ['SLURM_JOB_ID']
    DEST.mkdir(exist_ok=True)
    rows,full=collect()
    n,scores=analyse(rows)
    results=dict(total=len(full),unique_postwarm=len(rows),development=n,collisions=collisions(rows),scores=scores)
    # Numerical data for the interactive viewer. Model outputs for valid
    # snapshots only. Never use a shared prefix as an additional test case.
    chart=defaultdict(list)
    with (DEST/'predictions.csv').open() as f:
        for r in csv.DictReader(f):
            chart[r['trajectory']].append([int(r['anchor']),r['role'],int(r['a']),int(r['b'])]+
                [float(r[k]) for k in ('actual','counts','recent','compact','time','b_only')])
    for values in chart.values():values.sort()
    dump(DEST/'viewer.json',dict(**results,chart=chart))
    dump(DEST/'summary.json',results)
    print('verified',len(full),len(rows),n,results['collisions'])
    for s in scores:
        if s['section'] in ('held_schedule','new'):print(s)
