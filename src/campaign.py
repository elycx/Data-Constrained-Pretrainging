"""Generate immutable batches for one U. Only requested M=1 settings participate."""
import csv, hashlib, io, json, os
from collections import defaultdict
from itertools import product
from pathlib import Path
from fractions import Fraction
import training_recipe as rec
from search import decide, multiplier
from microbatch import selected

CODE=Path(__file__).resolve().parent
ROOT=CODE.parent
U=int(os.environ['LS_U'])*10**6
SEED=int(os.environ['LS_SEED'])
if SEED<0 or SEED>9999: raise ValueError("Unexpected seed")
HOME=Path(os.environ['LS_RUNS']).resolve()/f"u{U//10**6}_s{SEED}"
OUT=HOME/'results'
from grid import DEPTHS as DEPTH_MAP, LENGTHS as LENGTH_MAP, MICRO, LEVELS as LEVEL_MAP
MILLIONS=U//10**6
DEPTHS=DEPTH_MAP[MILLIONS]
LENGTHS=LENGTH_MAP[MILLIONS]
LEVELS=LEVEL_MAP[MILLIONS]
DEPTH_FILTER=None
CELLS=list(product(DEPTHS,LENGTHS,LEVELS))
CONFIG=ROOT/'configs'/f'u{MILLIONS}'
assert rec.VERSION=='paper-v1'
with (CONFIG/'initial_points.csv').open(encoding='utf-8-sig') as fp:
    INITIAL=[row for row in csv.DictReader(fp) if int(row['U_M'])*10**6==U]
REF={(int(x['depth']),int(x['LI']),round(float(x['A'])*100),int(x['i']),int(x['j'])):x for x in INITIAL}
assert len(INITIAL)==len(REF)==4*len(CELLS)
assert {k[:3] for k in REF}==set(CELLS)

def digest(b):
    return hashlib.sha256(b).hexdigest()

def get(path):
    return json.loads(path.read_text())

def write(path,content):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.new.'+str(os.getpid()))
    tmp.write_text(content)
    tmp.replace(path)

def write_json(path,obj):
    write(path,json.dumps(obj,allow_nan=False,default=float,indent=1,sort_keys=True)+'\n')

def point(d,li,a,i,j):
    assert (d,li,a) in CELLS
    ref=REF[d,li,a,0,0]
    n=rec.parameters(d)
    eta=float(ref['LR_multiplier'])*(multiplier(i)/multiplier(0))
    wd=float(ref['peak_WD'])*(multiplier(j)/multiplier(0))
    k=Fraction(a,100*(li-1))
    key=f'U{U//10**6}_D{d}_paper_v1_i{i}_j{j}_k{k.numerator}_{k.denominator}_I{li}'
    s=rec.stride(U)
    steps=rec.WARMUP+(10+li)*s
    cost=rec.cost(n,U,steps)
    de=rec.decay_positions(li,a)
    assert int(ref['N'])==n and int(ref['updates'])==steps and int(ref['C'])==cost
    assert list(map(int,ref['decay_epochs'].split()))==list(de)
    if (d,li,a,i,j) in REF:
        orig=REF[d,li,a,i,j]
        assert orig['setting']==key and all(int(orig[x])==v for x,v in
            [('M',1),('q',1),('seed',0),('LS',10),('snapshots',li+10),('warmup',200),
             ('effective_tokens',s*rec.TOKENS),('steps_per_epoch',s),('last_snapshot_C',cost)])
        assert float(orig['warmup_end_wd_factor'])==float(orig['stable_wd_factor'])==1
        assert abs(float(orig['LR_multiplier'])-eta)<1e-14 and abs(float(orig['peak_WD'])-wd)<1e-14
        eta,wd=float(orig['LR_multiplier']),float(orig['peak_WD'])
    if SEED: key+=f"_seed{SEED}"
    c=dict(id=key,seed=SEED,depth=d,N=n,LS=10,LI=li,A=a/100,i=i,j=j,q=1,M=1,
           peak_lr_scale=eta,peak_wd=wd,elr=eta*wd,decay_epochs_in_interval=ref['decay_epochs'],
           device_batch=MICRO[d],**rec.metadata(n,U))
    b=dict(id=key,seed=SEED,U=U,depth=d,N=n,LS=10,LI=li,A=a/100,q=1,M=1,tag='M1',
           rows=rec.BATCH*steps,updates=steps,snapshots=li+10,snapshot_policy='all_epochs',
           resets=0,C_actual=cost,last_snapshot_C=cost,recipe=rec.VERSION,
           elr=eta*wd,peak_wd=wd,lr_multiplier=eta,i=i,j=j)
    return c,b

def records():
    rows=[]
    batches={}
    for p in sorted(OUT.glob('U*/complete.json')):
        info=get(p)
        key=p.parent.name
        path=p.parent/'M1'/'result.json'
        raw=path.read_bytes()
        assert info['result_sha256']==digest(raw) and key==info['key']
        r=json.loads(raw)
        b=r['budget']
        cfg,check=point(b['depth'],b['LI'],round(b['A']*100),b['i'],b['j'])
        assert (DEPTH_FILTER is None or b['depth']==DEPTH_FILTER) and b==check and b['id']==key and len(r['weights'])==b['snapshots'] and r['gap']<=1e-7
        d=b['depth']
        if d not in batches:
            batches[d]=selected(HOME,d,digest((HOME/'manifest.json').read_bytes()))
        cfg['device_batch']=batches[d]
        assert get(p.parent/'config.json')==dict(config=cfg,budget=b)
        rows.append({**b,'microbatch':batches[d],**{k:r[k] for k in ('calib_nll','val_nll','dev_nll','test_nll',
            'active','ess','gap','best_individual','mean_individual','mean_gain','weighted_gain','job')}})
    return rows

def next_groups(rows):
    scores=defaultdict(dict)
    for r in rows:
        scores[r['depth'],r['LI'],round(r['A']*100)][r['i'],r['j']]=r['dev_nll']
    work=defaultdict(list)
    decisions=[]
    for d,li,a in CELLS:
        if DEPTH_FILTER is not None and d!=DEPTH_FILTER:continue
        sub=scores[d,li,a]
        v=decide(sub)
        decisions.append(dict(depth=d,LI=li,A=a/100,points=len(sub),**v))
        for i,j in v['need']:
            work[d,i,j].append([li,a])
    tasks=[]
    for (d,i,j),pairs in work.items():
        key=digest(json.dumps([U,d,i,j,pairs]+([SEED] if SEED else [])).encode())[:16]
        task=dict(key=key,depth=d,i=i,j=j,pairs=pairs)
        tasks.append(task)
    return tasks,decisions

def configs(task):
    return [point(task['depth'],li,a,task['i'],task['j']) for li,a in task['pairs']]

def tree(paths,start=0):
    seq=next(iter(paths.values()))
    end=start
    stop=min(map(len,paths.values()))
    while end<stop and all(p[end]==seq[end] for p in paths.values()):end+=1
    finished=[k for k,v in paths.items() if len(v)==end]
    split=defaultdict(dict)
    for k,v in paths.items():
        if len(v)>end:split[v[end]][k]=v
    assert end>start and (finished or len(split)>1)
    return list(paths),start,end,finished,[tree(sub,end) for sub in split.values()]

def counts(node):
    return node[2]-node[1]+sum(counts(v) for v in node[-1])

def check_full_tree(root):
    """Frozen leaf and epoch counts for a group covering every LI and A."""
    def leaves(node):
        return sum(leaves(child) for child in node[-1]) if node[-1] else 1
    expected_leaves,epochs={10:(6,493),20:(6,493),40:(6,342),80:(8,293)}[MILLIONS]
    assert leaves(root)==expected_leaves
    assert counts(root)==rec.WARMUP+epochs*rec.stride(U)

def report():
    rows=records()
    tasks,decisions=next_groups(rows)
    if rows:
        f=io.StringIO()
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
        write(HOME/'ensemble.csv',f.getvalue())
    status=dict(U=U,seed=SEED,recipe=rec.VERSION,scored=len(rows),stopped=sum(x['status']=='stop' for x in decisions),
                cells=decisions,next_groups=len(tasks))
    write_json(HOME/'search_status.json',status)
    print('SCORED',len(rows),'STOPPED',status['stopped'],'of',len(decisions),flush=True)
    return tasks
