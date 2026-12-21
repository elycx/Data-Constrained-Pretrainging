"""Budget-matched single trajectories with a rational, adjustable linear ramp."""
import fcntl, gc, hashlib, math, os, shutil, signal, sys, tempfile, time
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch
import power_third as history
from frequency import engine, read, digest, atomic_json, ROOT, basepath
from cim_common import DATA as DATA20
from cycle_budget_1e18 import model

SRC=Path(__file__).resolve().parent
OUT=history.OUT.parent/'q1_joint'
STOP=1797736860
BUDGET={'u10':(10**7,10**18),'u20':(2*10**7,10**18),'half':(10**7,5*10**17)}
def data(u):return DATA20 if u==2*10**7 else engine.DATA

def config(label,d,l,w,A,y):
    u,C=BUDGET[label]
    assert 7<=d<=12 and 65<=l<=195 and 30<=w<=130 and 20<=A<=100 and 0<=y<=75
    arch=model(d);n=arch['N']
    E=math.ceil(u/2048)
    rows=C//arch['row_flops']
    m,lead=divmod(rows,E)
    R=m+lead*2048/u
    elr=3.953e4*u**-1.0141*n**.2735*R**.1199
    wd=107.5*u**-.8702*n**.3978*R**.6600
    warm=math.ceil((200-math.ceil(lead/240))/math.ceil(E/240))
    assert lead and m>warm+1
    stages=['prefix']*warm
    total=Fraction(0);count=0
    for i in range(m-warm):
        x=Fraction(i,m-warm-1)
        total+=Fraction(A,100)*max(0,100*x-y)/(100-y)
        dec=total>count
        count+=int(dec)
        assert count==math.ceil(total)
        stages.append('decay' if dec else 'stable')
    start=stages.index('decay')
    reuse=0
    if (label,d,l,w)==('u10',9,140,60):
        reuse=max([0]+[i for i in history.HISTORY if i<=start])
    key=f'{label}_d{d}_l{l}_w{w}_a{A}_y{y}'
    return dict(key=key,label=label,U=u,C=C,depth=d,N=n,lr=l/100,wd=w/100,A=A/100,y=y/100,q=1,
        peak_lr=(elr/wd)*l/100,peak_wd=wd*w/100,base_lr_multiplier=elr/wd,base_wd=wd,transfer_epochs=R,
        seed=0,batch=30,epochs=m,leading=lead,E=E,warm=warm,first=start+1,decays=count,stages=stages,
        rows=rows,flops=rows*arch['row_flops'],reuse=reuse,source=digest(__file__),scorer=digest(SRC/'period2h.py'),
        data=read(data(u).parent/'data_manifest.json'))
def role(c,i):return c['stages'][i-1] if i else 'prefix'

def verify(c):
    p=read(basepath(9))
    for name,h in p['source_sha256'].items():assert digest(ROOT/name)==h
    assert c['data']['train']['tokens']==c['U']
    assert all(c['data'][k]==p['data'][k] for k in ('val','calib'))
    assert c['flops']<=c['C'] and c['flops']>.99999*c['C']
    if c['U']==10**7 and 8<=c['depth']<=12:
        b=read(basepath(c['depth']).parents[2]/('c10' if c['label']=='u10' else 'c05')/f"d{c['depth']}"/'plan.json')
        for k in ('base_lr_multiplier','base_wd','leading','rows','transfer_epochs'):assert abs(c[k]-b[k])<1e-12,k
        assert b['whole']==c['epochs'] and b['arch']['N']==c['N']
    if c['reuse']:
        pre=history.history(c['reuse'])
        ref=history.config('p'+str(c['reuse']))
        for k in ('seed','depth','N','leading','peak_lr','peak_wd'):assert c[k]==ref[k]
        assert len(pre)==c['reuse'] and all(s['role']==role(c,s['anchor']) for s in pre)

def audit(c):
    folder=OUT/c['key']
    r=read(folder/'result.json');g=read(folder/'complete.json')
    assert r['config']==g['config']==c
    seq=g['snapshots']
    assert len(seq)==len(r['weights'])==c['epochs']
    assert [s['anchor'] for s in seq]==list(range(1,c['epochs']+1))
    assert [s['role'] for s in seq]==c['stages']
    assert all(s['calib']['tokens']==2097152 and s['val']['tokens']==9998336 for s in seq)
    assert min(r['weights'])>=0 and abs(sum(r['weights'])-1)<1e-9 and r['gap']<=1e-7
    rows=read(folder/'rows.json')
    assert len(rows)==4882 and abs(sum(rows)/4882-r['validation_nll'])<1e-9
    return r

def train(c,folder,bulk):
    import torch,numpy as np,worker
    from cycle_grid import runtime as rt
    u,E=c['U'],c['E']
    DATA=data(u)
    rt.check_sources(read(basepath(9)))
    rt.trainer.DATA,rt.trainer.E,rt.trainer.U=DATA,E,u
    rt.E,rt.U,rt.targets_at=E,u,lambda r,U=u:r//E*U+(r%E)*2048
    signal.signal(signal.SIGTERM,rt.request_stop)
    spec=dict(seed=c['seed'],depth=c['depth'],N=c['N'],wd=c['base_wd'],lr_multiplier=c['base_lr_multiplier'],transfer_epochs=c['transfer_epochs'])
    bundle=rt.build(spec,c['batch'])
    model,opt,compiled,loader=bundle
    group=dict(lr=c['lr'],wd=c['wd'])
    snaps=[]
    done=-1
    if c['reuse']:
        done=c['reuse']
        state=rt.saved_state(history.OUT/f'p{done}')
        assert state['identity']==history.config(f'p{done}') and state['snapshots']==history.prefix(done)
        assert state['completed']==done
        rt.restore(state,model,opt)
        del state
        snaps=history.history(done)
        print('RESTORE',c['key'],done)
    print('START',c['key'],c['U'],c['flops'],c['peak_lr'],c['peak_wd'],torch.cuda.get_device_name(),torch.__version__)
    # Preserve the original stream of shuffled rows but keep the small corpus on device.
    train=torch.as_tensor(loader.tokens.astype(np.int64),device='cuda')
    y=torch.nn.functional.pad(train,(0,E*2048-len(train)),value=-100).view(-1,2048)
    x=torch.nn.functional.pad(train[:-1],(1,E*2048-len(train)),value=50256).view(-1,2048)
    indices=[0,1,4567,E-1]
    def get(ids):
        ix=torch.tensor(ids,device='cuda')
        return x[ix],y[ix]
    assert all(torch.equal(a,b) for a,b in zip(get(indices),loader.get(indices)))
    loader.get=get
    splits={}
    for split in rt.SPLITS:
        raw=np.memmap(DATA/f'{split}.bin',dtype=np.uint16,mode='r')
        tokens=torch.as_tensor(raw.astype(np.int64),device='cuda')
        length=(len(raw)-1)//2048*2048
        splits[split]=(tokens[:length].view(-1,2048),tokens[1:length+1].view(-1,2048))
    @torch.no_grad()
    def evaluate(split):
        a,b=splits[split]
        model.eval()
        out=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for off in range(0,len(a),30):
                xx,yy=a[off:off+30],b[off:off+30]
                out.append(-compiled(xx,yy,reduction='none').float().flatten())
        model.train()
        z=torch.cat(out).cpu().numpy()
        assert len(z)==a.numel() and np.isfinite(z).all()
        frame=rt.compress(z)
        with rt.pack_path(bulk,split).open('ab') as f:
            offset=f.tell()
            f.write(frame)
        return dict(nll=float(-z.mean(dtype=np.float64)),tokens=len(z),bytes=len(frame),offset=offset,sha256=hashlib.sha256(z).hexdigest())
    saved=time.monotonic()
    for i in range(done+1,c['epochs']+1):
        if time.time()>=STOP or rt.STOP:raise SystemExit(75)
        a=0 if not i else c['leading']+(i-1)*E
        b=c['leading']+i*E
        stage=role(c,i)
        steps=0 if not i else math.ceil(c['leading']/240)+(i-1)*math.ceil(E/240)
        # 'branch' selects the one-epoch cooling schedule in segment. No state restoration.
        loss=worker.segment(bundle,a,b,group,steps,branch=stage=='decay')
        if i:
            row=dict(anchor=i,role=stage,train_nll=loss,job=os.environ['SLURM_JOB_ID'])
            row.update({s:evaluate(s) for s in rt.SPLITS})
            snaps.append(row)
            print('EPOCH',i,c['epochs'],stage,row['calib']['nll'],round(time.time()))
        if i==c['epochs'] or time.monotonic()-saved>=420:
            atomic_json(folder/'progress.json',dict(config=c,snapshots=snaps))
            saved=time.monotonic()
    atomic_json(folder/'complete.json',dict(config=c,snapshots=snaps))

def run(key):
    import torch
    from cycle_grid import runtime as rt
    job=os.environ['SLURM_JOB_ID']
    folder=OUT/key
    c=read(folder/'config.json')
    assert c==config(c['label'],c['depth'],*[round(100*c[k]) for k in ('lr','wd','A','y')])
    verify(c)
    for k,meta in c['data'].items():assert digest(data(c['U'])/f'{k}.bin')==meta['sha256']
    scratch=Path('/dev/shm')
    need=18*2**30
    if shutil.disk_usage(scratch).free<need:scratch=Path(os.getenv('SLURM_TMPDIR') or '/tmp')
    assert shutil.disk_usage(scratch).free>=need
    with (folder/'lock').open('a+') as lock,patch.object(engine,'role',role):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (folder/'result.json').exists():return audit(c)
        attempt=Path(tempfile.mkdtemp(dir=folder,prefix='attempt_'+job+'_'))
        with tempfile.TemporaryDirectory(dir=scratch,prefix=f'q1_{job}_') as tmp:
            bulk=Path(tmp)
            train(c,attempt,bulk)
            seq=read(attempt/'complete.json')['snapshots']
            assert [s['role'] for s in seq]==c['stages']
            gc.collect();torch.cuda.empty_cache()
            original=rt.read_snapshot
            def fetch(path,split,s):
                i=s['anchor']
                if i<=c['reuse']:path=history.OUT/('p'+str(next(n for n in history.HISTORY if n>=i)))
                return original(path,split,s)
            with patch.object(rt,'read_snapshot',fetch):
                engine.score(dict(c,reuse=0),attempt,bulk,seq)
            r=read(attempt/'result.json')
            assert r['config']==dict(c,reuse=0)
            r['config']=c
            atomic_json(folder/'complete.json',dict(config=c,snapshots=seq))
            atomic_json(folder/'rows.json',read(attempt/'rows.json'))
            atomic_json(folder/'result.json',r)
            r=audit(c)
            print('VERIFIED',key,r['calibration_nll'],r['validation_nll'],r['active'])

if __name__=='__main__':
    if sys.argv[1]=='plan':
        for label in BUDGET:
            for d in (8,9,10):
                c=config(label,d,140,60,80,30);verify(c)
                print(c['key'],c['epochs'],c['warm'],c['first'],c['decays'],c['flops'],c['peak_lr'],c['peak_wd'])
        for y in range(5):
            c=config('u10',9,140,60,100,10*y)
            assert c['stages']==[r[1] for r in history.linear.schedule(9,y)]
    else:run(sys.argv[1])
