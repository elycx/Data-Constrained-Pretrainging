"""Second power sweep. Reuse the first grid at 54 and extend its stable stream to 75."""
import power_grid as first
import csv, fcntl, gc, hashlib, itertools, math, os, shutil, sys, tempfile
from decimal import Decimal, localcontext
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import frequency as linear
from frequency import engine, read, digest, atomic_json, basepath, ROOT
OUT=linear.OUT.parent/'u10_power_next'
SHARED='y2_A9_q5'
SRC=Path(__file__).resolve().parent
PLAN=read(basepath(9))
PRE={2:54,3:75}
GRID=list(itertools.product((2,3),(8,9),(5,6)))
SHA=digest(Path(__file__))
def key(y,A,q):return f'y{y}_A{A}_q{q}'

@lru_cache(None)
def schedule(y,A,q,prec=45):
    assert (y,A,q) in GRID
    seq=[]
    with localcontext() as ctx:
        ctx.prec=prec
        total=Decimal(0);n=0
        for i in range(1,227):
            if i<=10:
                seq.append((i,'prefix',None,0.,0.,0))
                continue
            x=Decimal(i-11)/215
            z=max(Decimal(0),Decimal((i-11)*10-215*y)/(215*(10-y)))
            f=Decimal(A)/10*z**(Decimal(q)/10)
            total+=f
            decay=total>n
            n+=int(decay)
            assert 0<=n-total<1 and 0<=f<=1
            seq.append((i,'decay' if decay else 'stable',float(x),float(f),float(total),n))
        assert next(r[0] for r in seq if r[1]=='decay')==PRE[y]+1
    return tuple(seq)

def config(k):
    if k in ('p32','p54',SHARED):return first.config(k)
    c=linear.config(1,9,140,60)
    for field in ('schedule','decays','y10'):c.pop(field)
    c.update(key=k,source=SHA)
    if k=='p75':
        end=int(k[1:])
        c.update(epochs=end,flops=(PLAN['leading']+end*4883)*PLAN['arch']['row_flops'],
                 reuse=54)
    else:
        v=next(v for v in GRID if key(*v)==k)
        seq=schedule(*v)
        c.update(params=list(v),reuse=PRE[v[0]],decays=seq[-1][-1],
            schedule=hashlib.sha256(bytes(r[1]=='decay' for r in seq)).hexdigest())
    return c

def role(c,i):
    if i<=10:return 'prefix'
    if 'params' not in c:return 'stable'
    return schedule(*c['params'])[i-1][1]

def plan():
    OUT.mkdir(parents=True,exist_ok=True)
    assert PLAN['leading']==1211 and PLAN['warmup_updates']==200 and PLAN['whole']==226
    assert shutil.which('zstd')
    for p,h in PLAN['source_sha256'].items():assert digest(ROOT/p)==h
    ref=read(linear.OUT/'y2_d9_l140_w60_s0/config.json')
    prior=read(first.OUT/'plan.json')
    assert first.SHA==prior['source'] and digest(SRC/'frequency.py')==prior['linear']
    assert digest(ROOT/'reproduction/cim_fine/cim_select.py')==prior['scorer']
    for k in ('p32','p54',SHARED):
        path=OUT/k
        if not path.exists():path.symlink_to(first.OUT/k,target_is_directory=True)
        assert path.resolve()==(first.OUT/k).resolve()
    r=first.audit(config(SHARED))
    assert r['job']=='161134' and read(first.OUT/'states.json')[r['job']]['state']=='COMPLETED'
    assert schedule(2,9,5)==first.schedule(2,9,5)
    print('reused',r['job'],r['validation_nll'])
    cases=[config('p54'),config('p75')]
    for v in GRID:
        c=config(key(*v));seq=schedule(*v)
        assert [x[1] for x in seq]==[x[1] for x in schedule(*v,80)]
        y,A,q=(n/10 for n in v)
        expected=0;terms=[]
        for i,t,x,f,total,n in seq[10:]:
            terms.append(A*max(0,(x-y)/(1-y))**q)
            assert abs(sum(terms)-total)<1e-10
            assert (math.fsum(terms)>expected)==(t=='decay')
            expected=n
        for k in ('plan','seed','code','worker','epochs','N','flops','peak_lr','peak_wd','leading'):
            assert ref[k]==c[k]
        path=OUT/(c['key']+'.csv')
        if not path.exists():
            with path.open('x') as f:
                w=csv.writer(f);w.writerow(['anchor','role','x','frequency','target','actual']);w.writerows(seq)
        with path.open() as f:assert [r['role'] for r in csv.DictReader(f)]==[r[1] for r in seq]
        print(c['key'],c['reuse'],c['decays'],seq[-1][1],c['flops'])
        cases.append(c)
    assert len({c['schedule'] for c in cases[2:]})==8
    obj=dict(configs=cases,source=SHA,linear=digest(SRC/'frequency.py'),scorer=digest(ROOT/'reproduction/cim_fine/cim_select.py'),
        rule='x=(i-11)/215, f=A*max(0,(x-y)/(1-y))**q; decay if cumulative target > prior count',
        parameters='params = [10*y,10*A,10*q]',objective='calibration_nll')
    if not (OUT/'plan.json').exists():atomic_json(OUT/'plan.json',obj)
    assert read(OUT/'plan.json')==obj

def check_seq(c,seq,start):
    assert [s['anchor'] for s in seq]==list(range(start+1,c['epochs']+1))
    for s in seq:
        assert s['role']==role(c,s['anchor'])
        assert s['calib']['tokens']==2097152 and s['val']['tokens']==9998336

def prefix(end):
    p=OUT/f'p{end}'
    meta=read(p/'ready.json');c=config(p.name)
    assert meta['config']==c
    check_seq(c,meta['snapshots'],c['reuse'])
    for name,n in meta['sizes'].items():assert (p/name).stat().st_size==n
    return meta['snapshots']

def history(end):
    return prefix(32)+prefix(54)+(prefix(75) if end==75 else [])

def audit(c):
    folder=OUT/c['key']
    r=read(folder/'result.json')
    g=read(folder/'complete.json')
    assert r['config']==g['config']==c
    seq=g['snapshots']
    check_seq(c,seq,0)
    assert seq[:c['reuse']]==history(c['reuse'])
    assert r['ids']==[s['role']+'-'+str(s['anchor']) for s in seq]
    assert len(r['weights'])==226 and abs(sum(r['weights'])-1)<1e-9 and min(r['weights'])>=0
    assert r['gap']<=1e-7
    rows=read(folder/'rows.json')
    assert len(rows)==4882 and abs(sum(rows)/len(rows)-r['validation_nll'])<1e-9
    return r

def run(k):
    import torch
    from cycle_grid import runtime as rt
    c=config(k);folder=OUT/k
    job=os.environ['SLURM_JOB_ID']
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    obj=read(OUT/'plan.json')
    assert c in obj['configs'] and obj['source']==SHA and obj['linear']==digest(SRC/'frequency.py')
    assert obj['scorer']==digest(ROOT/'reproduction/cim_fine/cim_select.py')
    folder.mkdir(exist_ok=True)
    scratch=Path('/dev/shm')
    if shutil.disk_usage(scratch).free<18*2**30:scratch=Path(os.getenv('SLURM_TMPDIR') or '/tmp')
    assert shutil.disk_usage(scratch).free>=18*2**30
    with (folder/'lock').open('a+') as lock, patch.object(engine,'role',role):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (folder/'ready.json').exists():return prefix(c['epochs'])
        if (folder/'result.json').exists():return audit(c)
        if not (folder/'config.json').exists():atomic_json(folder/'config.json',c)
        assert read(folder/'config.json')==c
        attempt=Path(tempfile.mkdtemp(dir=folder,prefix='attempt_'+job+'_'))
        atomic_json(attempt/'run.json',dict(job=job,config=c,torch=torch.__version__))
        with tempfile.TemporaryDirectory(dir=scratch,prefix=f'power_{job}_') as tmp:
            bulk=Path(tmp);reuse=c['reuse']
            if reuse:
                pre=prefix(reuse)
                state=rt.saved_state(OUT/f'p{reuse}')
                assert state['identity']==config(f'p{reuse}') and state['snapshots']==pre and state['completed']==reuse
                state.update(identity=c,snapshots=[])
                (bulk/'work').mkdir()
                torch.save(state,bulk/'work/restart_0.pt')
                atomic_json(bulk/'work/restart.json',dict(slot=0,update=reuse,row=1211+4883*reuse,snapshots=0))
                del state
                print('RESTORE',k,reuse)
            engine.train(c,attempt,bulk)
            g=read(attempt/'complete.json')
            assert g['config']==c
            seq=g['snapshots']
            check_seq(c,seq,reuse)
            if 'params' not in c:
                ptr=rt.restart_pointer(bulk)
                assert ptr['update']==c['epochs'] and ptr['snapshots']==len(seq)
                (folder/'work').mkdir(exist_ok=True)
                files=['work/restart.json','work/restart_%s.pt'%ptr['slot']]
                for split in rt.SPLITS:
                    files.append(rt.pack_path(bulk,split).name)
                sizes={}
                for name in files:
                    src=bulk/name;dest=folder/name
                    assert not dest.exists(),dest
                    shutil.copyfile(src,dest)
                    sizes[name]=src.stat().st_size
                    assert dest.stat().st_size==sizes[name]
                for split in rt.SPLITS:
                    for s in seq:rt.read_snapshot(folder,split,s)
                atomic_json(folder/'ready.json',dict(**g,sizes=sizes,job=job))
                prefix(c['epochs'])
                print('PREFIX VERIFIED',k)
                return
            seq=history(reuse)+seq
            check_seq(c,seq,0)
            gc.collect();torch.cuda.empty_cache()
            original=rt.read_snapshot
            def fetch(path,split,s):
                i=s['anchor']
                if i<=reuse:path=OUT/('p32' if i<=32 else 'p54' if i<=54 else 'p75')
                return original(path,split,s)
            with patch.object(rt,'read_snapshot',fetch):
                engine.score(dict(c,reuse=0),attempt,bulk,seq)
            result=read(attempt/'result.json')
            assert result['config']==dict(c,reuse=0)
            result['config']=c
            atomic_json(folder/'complete.json',dict(config=c,snapshots=seq))
            atomic_json(folder/'rows.json',read(attempt/'rows.json'))
            atomic_json(folder/'result.json',result)
            r=audit(c)
            print('VERIFIED',k,r['calibration_nll'],r['validation_nll'],r['active'])

if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    elif sys.argv[1]=='prefix':run('p75')
    else:
        assert sys.argv[1]!=SHARED
        run(sys.argv[1])
