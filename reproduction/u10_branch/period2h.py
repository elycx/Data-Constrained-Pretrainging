"""Single trajectories: warmup/stable, then repeated decay and stable epochs."""
import argparse,fcntl,hashlib,math,os,signal,time
from pathlib import Path
from tune30 import read,atomic_json,digest,OUT,DATA,STORE,basepath,SRC,ROOT,decay
from run import identity
import suffix_full as old

DEST=OUT.parent/'u10_periodic_2h'
BULK=STORE.parent/'period2h'
STOP=1797521900
# depth, peak LR, peak WD (hundredths), complete stable epochs, n, m
INITIAL=[(9,100,70,56,2,2),(9,100,70,56,4,2),(9,100,70,113,2,2),
         (9,110,65,56,4,2),(9,90,80,56,2,2),(10,90,80,90,2,2),(10,90,80,135,4,2)]

def config(v):
    d,l,w,start,n,m=v
    p=read(basepath(d))
    assert p['U']==10000000 and p['batch']==30 and p['rows_per_epoch']==4883
    assert 10<=start<p['whole'] and n>0 and m>0
    assert p['rows']*p['arch']['row_flops']==p['actual_flops']<=10**18
    assert p['leading']+p['whole']*4883==p['rows']
    reuse=start if (d,l,w)==(10,90,80) and start in (45,90,135) else 0
    tag=f'd{d}_l{l}_w{w}_p{start}_n{n}_m{m}'
    return dict(key=tag,depth=d,N=p['arch']['N'],lr=l/100,wd=w/100,start=start,n=n,m=m,
                peak_lr=p['base_lr_multiplier']*l/100,peak_wd=p['base_wd']*w/100,reuse=reuse,
                epochs=p['whole'],prefix_epochs=start+p['leading']/4883,flops=p['actual_flops'],
                plan=digest(basepath(d)),code=digest(Path(__file__)),seed=0)

def role(c,i):
    if i<=c['start']:return 'prefix'
    return 'decay' if (i-c['start']-1)%(c['n']+c['m'])<c['n'] else 'stable'

def plan():
    for v in INITIAL:
        c=config(v)
        p=read(basepath(v[0]))
        for f,h in p['source_sha256'].items():
            assert digest(ROOT/f)==h
        if c['reuse']:
            assert old.state_file(c['reuse']).is_file()
            for j in range(c['reuse']//45):
                old.predictions('stable',j)
        print(c['key'],c['epochs'],c['flops'],c['reuse'])
    for split,h in p['data'].items():
        assert digest(DATA/f'{split}.bin')==h['sha256']
    assert time.time()<STOP
    if not (DEST/'initial.json').exists():
        atomic_json(DEST/'initial.json',dict(deadline=STOP,configs=[config(v) for v in INITIAL]))

def score(c,folder,bulk,snaps):
    import torch,numpy as np
    from cycle_grid import runtime as rt
    from cim_fine.cim_select import Fits
    rows=[]
    for j in range(c['reuse']//45):
        path,items=old.predictions('stable',j)
        rows.extend((path,s,'prefix') for s in items)
    rows.extend((bulk,s,s['role']) for s in snaps)
    assert [s['anchor'] for _,s,_ in rows]==list(range(1,c['epochs']+1))
    assert all(role(c,s['anchor'])==r for _,s,r in rows)
    labels=[f"{r}-{s['anchor']}" for _,s,r in rows]
    X=np.stack([rt.read_snapshot(path,'calib',s) for path,s,r in rows])
    fits=Fits(X,labels,folder/'fits')
    assert fits.backend=='cuda'
    sol=fits.fit(list(range(len(rows))))
    assert sol['gap']<=1e-7
    w=np.array(sol['weights'])
    assert abs(w.sum()-1)<1e-9 and w.min()>=0
    active={r:sum(1 for wi,(_,s,t) in zip(w,rows) if wi>1e-10 and r==t) for r in ('prefix','decay','stable')}
    mass={r:float(sum(wi for wi,(_,s,t) in zip(w,rows) if r==t)) for r in active}
    res=dict(config=c,calibration_nll=sol['loss'],weights=w.tolist(),ids=labels,gap=sol['gap'],
             active=active,mass=mass,job=os.environ['SLURM_JOB_ID'])
    atomic_json(folder/'selection.json',res)
    print('CALIB',c['key'],sol['loss'],active)
    del fits,X
    pred=torch.zeros(9998336,device='cuda',dtype=torch.float64)
    for wi,(path,s,r) in zip(w,rows,strict=True):
        if wi>0:
            values=rt.read_snapshot(path,'val',s)
            assert abs(-values.mean(dtype=np.float64)-s['val']['nll'])<1e-8
            pred.add_(torch.tensor(values,dtype=torch.float64,device='cuda').exp_(),alpha=float(wi))
    seq=-pred.log().view(4882,2048).mean(1).cpu().numpy()
    assert np.isfinite(seq).all()
    res.update(validation_nll=float(seq.mean()),finished=time.time())
    atomic_json(folder/'rows.json',seq.tolist())
    atomic_json(folder/'result.json',res)
    print('FINAL',c['key'],sol['loss'],res['validation_nll'],mass)

def train(c,folder,bulk):
    import torch,numpy as np,worker
    from cycle_grid import runtime as rt
    p=read(basepath(c['depth']))
    rt.check_sources(p)
    worker.configure_data()
    signal.signal(signal.SIGTERM,rt.request_stop)
    spec=dict(seed=0,depth=c['depth'],N=c['N'],wd=p['base_wd'],lr_multiplier=p['base_lr_multiplier'],transfer_epochs=p['transfer_epochs'])
    bundle=rt.build(spec,p['batch'])
    model,opt,compiled,loader=bundle
    group=dict(lr=c['lr'],wd=c['wd'])
    snaps=[]
    done=-1
    if rt.restart_pointer(bulk):
        state=rt.saved_state(bulk)
        assert state['identity']==c
        rt.restore(state,model,opt)
        done=state['completed']
        snaps=state['snapshots']
        del state
    elif c['reuse']:
        done=c['reuse']
        state=torch.load(old.state_file(done),map_location='cpu',weights_only=False)
        assert state['identity']==identity(done,p) and state['updates']==17+21*done
        rt.restore(state,model,opt)
        del state
    rt.trim_pack(bulk,snaps)
    assert [s['anchor'] for s in snaps]==list(range(c['reuse']+1,done+1))
    print('START',c,done,torch.cuda.get_device_name(),torch.__version__)
    # Preserve the original stream of shuffled rows but keep the small corpus on device.
    train=torch.as_tensor(loader.tokens.astype(np.int64),device='cuda')
    y=torch.nn.functional.pad(train,(0,4883*2048-len(train)),value=-100).view(-1,2048)
    x=torch.nn.functional.pad(train[:-1],(1,4883*2048-len(train)),value=50256).view(-1,2048)
    indices=[0,1,4567,4882]
    def get(ids):
        ix=torch.tensor(ids,device='cuda')
        return x[ix],y[ix]
    assert all(torch.equal(a,b) for a,b in zip(get(indices),loader.get(indices)))
    loader.get=get
    splits={}
    for split in rt.SPLITS:
        raw=np.memmap(DATA/f'{split}.bin',dtype=np.uint16,mode='r')
        u=torch.as_tensor(raw.astype(np.int64),device='cuda')
        length=(len(raw)-1)//2048*2048
        splits[split]=(u[:length].view(-1,2048),u[1:length+1].view(-1,2048))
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
        a=0 if not i else p['leading']+(i-1)*4883
        b=p['leading']+i*4883
        stage=role(c,i)
        steps=0 if not i else math.ceil(p['leading']/240)+(i-1)*21
        # 'branch' selects the one-epoch cooling schedule in segment. No state restoration.
        loss=worker.segment(bundle,a,b,group,steps,branch=stage=='decay')
        if i:
            row=dict(anchor=i,role=stage,train_nll=loss,job=os.environ['SLURM_JOB_ID'])
            row.update({s:evaluate(s) for s in rt.SPLITS})
            snaps.append(row)
            print('EPOCH',i,c['epochs'],stage,row['calib']['nll'],round(time.time()))
        if i==c['epochs'] or time.monotonic()-saved>=420:
            rt.save_state(bulk,model,opt,c,i,b,snaps)
            atomic_json(folder/'progress.json',dict(config=c,snapshots=snaps))
            saved=time.monotonic()
    atomic_json(folder/'complete.json',dict(config=c,snapshots=snaps))

def trial(c):
    assert os.environ['SLURM_JOB_ID'] and time.time()<STOP
    folder,bulk=DEST/c['key'],BULK/c['key']
    for path in (folder,bulk):path.mkdir(parents=True,exist_ok=True)
    with (folder/'lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (folder/'config.json').exists():atomic_json(folder/'config.json',c)
        assert read(folder/'config.json')==c
        if not (folder/'complete.json').exists():train(c,folder,bulk)
        if not (folder/'result.json').exists():
            import gc,torch
            gc.collect();torch.cuda.empty_cache()
            done=read(folder/'complete.json')
            assert done['config']==c
            score(c,folder,bulk,done['snapshots'])
        for slot in (0,1):(bulk/'work'/f'restart_{slot}.pt').unlink(missing_ok=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['plan','initial','trial'])
    ap.add_argument('values',type=int,nargs='*')
    args=ap.parse_args()
    if args.mode=='plan':plan()
    elif args.mode=='initial':
        idx=int(os.environ['SLURM_ARRAY_TASK_ID'])
        c=config(INITIAL[idx])
        assert c==read(DEST/'initial.json')['configs'][idx]
        trial(c)
    else:trial(config(args.values))
