"""Linear ramp of the target frequency, with cumulative integer error tracking."""
import csv,fcntl,hashlib,math,os,shutil,socket,sys,tempfile,time
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch
import period2h as engine
from period2h import ROOT,read,digest,atomic_json,basepath

OUT=engine.DEST.parent/'u10_frequency'
DEADLINE=int(os.environ.get('SLURM_JOB_END_TIME','0')) or math.inf
SHA=digest(Path(__file__))
engine.STOP=DEADLINE

@lru_cache(None)
def schedule(d,y10):
    p=read(basepath(d))
    assert d in (8,9,10,11) and 0<=y10<10
    W=p['warmup_updates']
    E=p['rows_per_epoch']
    assert W==200 and E==4883 and p['U']==10000000 and p['C']==10**18
    # The first partial chunk precedes anchor 1; 21 updates per whole epoch.
    warm=math.ceil((W-math.ceil(p['leading']/240))/math.ceil(E/240))
    M=p['whole']-warm
    target=Fraction(0)
    done=0
    rows=[]
    for i in range(1,p['whole']+1):
        if i<=warm:
            rows.append((i,'prefix',None,0,0,0))
            continue
        j=i-warm-1
        x=Fraction(j,M-1)
        f=max(Fraction(0),(10*x-y10)/(10-y10))
        target+=f
        decay=target>done
        done+=int(decay)
        assert done==math.ceil(target) and 0<=done-target<1
        assert decay or f<1
        rows.append((i,'decay' if decay else 'stable',float(x),float(f),float(target),done))
    assert rows[warm][2]==0 and rows[warm][1]=='stable'
    assert rows[-1][2:4]==(1.,1.) and rows[-1][1]=='decay'
    return tuple(rows)

def config(y10,d,l,w,seed=0):
    assert 100<=l<=190 and 35<=w<=85 and seed in (0,1,2,3)
    seq=schedule(d,y10)
    p=read(basepath(d))
    warm=sum(r[1]=='prefix' for r in seq)
    assert p['batch']==30 and p['actual_flops']==p['rows']*p['arch']['row_flops']
    assert 9.999e17<=p['actual_flops']<=10**18
    return dict(key=f'y{y10}_d{d}_l{l}_w{w}_s{seed}',y10=y10,depth=d,N=p['arch']['N'],
        lr=l/100,wd=w/100,peak_lr=p['base_lr_multiplier']*l/100,peak_wd=p['base_wd']*w/100,
        seed=seed,epochs=p['whole'],start=warm,reuse=0,leading=p['leading'],decays=seq[-1][-1],
        flops=p['actual_flops'],plan=digest(basepath(d)),source=SHA,code=digest(Path(engine.__file__)),
        worker=digest(ROOT/'reproduction/u10_trunk/worker.py'),
        schedule=hashlib.sha256(bytes(int(s[1]=='decay') for s in seq)).hexdigest())

def role(c,i):
    return schedule(c['depth'],c['y10'])[i-1][1] if i else 'prefix'

def verify(c):
    p=read(basepath(c['depth']))
    for path,h in p['source_sha256'].items():
        assert digest(ROOT/path)==h
    assert p['leading']+c['epochs']*4883==p['rows']
    print(c['key'],c['N'],c['start'],c['epochs'],c['decays'],[r[0] for r in schedule(c['depth'],c['y10']) if r[1]=='decay'][:7])

def plan():
    OUT.mkdir(parents=True,exist_ok=True)
    for d in (9,):
        for y in (3,4):
            c=config(y,d,140,60)
            verify(c)
            path=OUT/f'schedule_d{d}_y{y}.csv'
            if not path.exists():
                with path.open('x') as f:
                    w=csv.writer(f)
                    w.writerow(['anchor','role','x','f','target_cumulative','actual_cumulative'])
                    w.writerows(schedule(d,y))
    meta=dict(ys=[.3,.4],depth=9,code=SHA,source=engine.ROOT.as_posix(),objective='calibration_nll',
        x='j/(M-1), j=0..M-1 after completing the warmup-containing epoch',
        f='max(0,(x-y)/(1-y))',decision='sum(f through this epoch) > count(decay strictly before this epoch)',
        warmup_updates=200,scorer=digest(ROOT/'reproduction/cim_fine/cim_select.py'))
    path=OUT/'design_y34.json'
    if not path.exists():atomic_json(path,meta)
    assert read(path)==meta

def audit(c):
    folder=OUT/c['key']
    result=read(folder/'result.json')
    group=read(folder/'complete.json')
    if result['config']['source']!=SHA:
        # Historical trials keep their original source identity. Verify every
        # other field, including the exact schedule and training code.
        old=digest(OUT/'frequency_v1.py')
        assert old==read(OUT/'design.json')['code'] and c['y10'] in (0,1,2)
        c=dict(c,source=old)
    assert group['config']==result['config']==c
    seq=group['snapshots']
    assert len(seq)==c['epochs'] and [s['anchor'] for s in seq]==list(range(1,len(seq)+1))
    assert all(s['role']==role(c,s['anchor']) for s in seq)
    assert [s['role']+'-'+str(s['anchor']) for s in seq]==result['ids']
    assert result['gap']<=1e-7 and min(result['weights'])>=0
    assert len(result['weights'])==len(seq) and abs(sum(result['weights'])-1)<1e-9
    assert all(s['val']['tokens']==9998336 and s['calib']['tokens']==2097152 for s in seq)
    v=read(folder/'rows.json')
    assert len(v)==4882 and abs(sum(v)/len(v)-result['validation_nll'])<1e-9
    return result

def run(c):
    import torch
    from cycle_grid import runtime as rt
    import gc
    job=os.environ['SLURM_JOB_ID']
    verify(c)
    assert read(OUT/'design_y34.json')['code']==SHA
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    folder=OUT/c['key']
    folder.mkdir(exist_ok=True)
    with (folder/'lock').open('a+') as lock,patch.object(engine,'role',role):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (folder/'config.json').exists():atomic_json(folder/'config.json',c)
        assert read(folder/'config.json')==c
        if (folder/'result.json').exists():
            print('EXISTING',audit(c)['validation_nll'])
            return
        build=rt.build
        def set_seed(spec,batch):
            return build(dict(spec,seed=c['seed']),batch)
        scratch=Path('/dev/shm')
        need=18*1024**3
        if not scratch.is_dir() or shutil.disk_usage(scratch).free<need:
            scratch=Path(os.getenv('SLURM_TMPDIR') or '/tmp')
        assert shutil.disk_usage(scratch).free>=need
        # Large per-token frames and restart slots are ephemeral. The share gets
        # immutable per-attempt manifests plus the complete scores and weights.
        attempt=Path(tempfile.mkdtemp(dir=folder,prefix='attempt_'+job+'_'))
        with tempfile.TemporaryDirectory(dir=scratch,prefix='frequency_'+job+'_') as work,patch.object(rt,'build',set_seed):
            bulk=Path(work)
            print('SCRATCH',bulk,socket.gethostname(),torch.__version__)
            atomic_json(attempt/'run.json',dict(job=job,host=socket.gethostname(),config=c))
            engine.train(c,attempt,bulk)
            group=read(attempt/'complete.json')
            assert group['config']==c and len(group['snapshots'])==c['epochs']
            gc.collect()
            torch.cuda.empty_cache()
            engine.score(c,attempt,bulk,group['snapshots'])
            assert read(attempt/'result.json')['finished']<=DEADLINE
            for name in ('complete.json','rows.json','result.json'):
                atomic_json(folder/name,read(attempt/name))
            r=audit(c)
            print('VERIFIED',c['key'],r['calibration_nll'],r['validation_nll'],r['active'])

if __name__=='__main__':
    if sys.argv[1]=='plan':plan()
    elif sys.argv[1]=='trial':run(config(*map(int,sys.argv[2:])))
    else:raise ValueError(sys.argv[1])
