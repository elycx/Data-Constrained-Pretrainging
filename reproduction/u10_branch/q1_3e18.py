"""Out-of-sample 20M, 3e18 q=1 experiment. The original fit stays frozen."""
from q1_joint import *
import q1_joint as q
import q1_recipe as rec
from fractions import Fraction
import datetime,subprocess,shlex,re

OUT=q.OUT.parent/'q1_3e18'
U,C=20_000_000,3*10**18
CASES=('formula','wd','transfer','larger')
HOME=Path('/cfs/homes/xcyle')
SLOTS=HOME/'project_artifacts'/'q1_3e18_scratch'
def config(key):
    assert key in CASES
    d=13 if key=='larger' else 12
    arch=model(d)
    n,rf=rec.arch(d)
    assert (arch['N'],arch['row_flops'])==(n,rf)
    E=math.ceil(U/2048);rows=C//rf
    m,lead=divmod(rows,E)
    R=rec.epochs(U,C,rf)
    base_lr,base_wd=rec.peaks(U,n,R,1,1)
    p=rec.recommend(U,C,n)['fit']
    y,A,l,w=[p[z] for z in ('y','A','lr','wd')]
    if key=='wd':w=1.76/base_wd
    if key=='transfer':
        old=read(q.OUT/'double_d12_l115_w85_a90_y35/result.json')['config']
        assert old['N']==n and old['U']==U and old['q']==1
        y,A,l,w=[old[z] for z in ('y','A','lr','wd')]
    warm=math.ceil((200-math.ceil(lead/240))/math.ceil(E/240))
    seq=['prefix']*warm;cum=Fraction(0);count=0
    yf,af=Fraction(str(y)),Fraction(str(A))
    for i in range(m-warm):
        x=Fraction(i,m-warm-1)
        cum+=af*max(x-yf,0)/(1-yf)
        decay=cum>count
        seq.append('decay' if decay else 'stable')
        count+=int(decay)
        assert count==math.ceil(cum)
    assert m==len(seq) and lead>0 and .99999*C<rows*rf<=C
    return dict(label='triple',key=key,depth=d,N=n,U=U,C=C,q=1,A=A,y=y,lr=l,wd=w,peak_lr=base_lr*l,peak_wd=base_wd*w,
          base_lr_multiplier=base_lr,base_wd=base_wd,transfer_epochs=R,flops=rows*rf,rows=rows,epochs=m,
          E=E,leading=lead,warm=warm,first=seq.index('decay')+1,decays=count,stages=seq,seed=0,reuse=0,batch=30,
          data=read(data(U).parent/'data_manifest.json'),sources={f:digest(SRC/f) for f in
          ['q1_3e18.py','q1_3e18.sh','q1_joint.py','q1_recipe.py','period2h.py']},fit=digest(rec.OUT/'model.json'))

def plan():
    assert shutil.which('zstd') and (ROOT/'.venv/bin/python').is_file()
    for key in CASES:
        c=config(key);verify(c)
        for k,v in c['data'].items():assert (data(U)/f'{k}.bin').stat().st_size==2*v['tokens']
        if key in ('formula','larger'):
            fit=rec.recommend(U,C,c['N'])['fit']
            assert abs(c['peak_lr']-fit['peak_lr_multiplier'])<1e-13 and abs(c['peak_wd']-fit['peak_wd'])<1e-13
        prev=0.;n=0
        for i,t in enumerate(c['stages'][c['warm']:]):
            x=i/(c['epochs']-c['warm']-1)
            prev+=c['A']*max(0,(x-c['y'])/(1-c['y']))
            assert (prev>n)==(t=='decay')
            n+=int(t=='decay')
        print(key,c['N'],c['transfer_epochs'],c['epochs'],c['first'],n,c['flops'],c['y'],c['A'],c['peak_lr']*.08,c['peak_wd'],c['peak_lr'])
        dest=OUT/key/'config.json'
        if not dest.is_file():atomic_json(dest,c)
        assert read(dest)==c
    assert config('wd')['stages']==config('formula')['stages']

def submit(key,retry=False):
    path=OUT/'jobs.json'
    jobs=read(path) if path.exists() else {}
    prior=[j for j in jobs if jobs[j]['key']==key]
    if prior and not retry:return
    if prior:
        state=subprocess.check_output(['sacct','-X','-j',prior[-1],'-nP','-o','State'],text=True).strip().split()[0]
        assert state in ['PREEMPTED','FAILED','TIMEOUT','CANCELLED','NODE_FAIL','OUT_OF_MEMORY']
    assert not (OUT/key/'result.json').exists()
    mins=277 if key=='larger' else 268
    if (SLOTS/key/'marker.json').is_file():mins=161
    cmd=['sbatch','-p','gpu','--qos=normal','-N1','-n1','-c8','--mem=64G','--gres=gpu:h100:1','-t',str(mins),
         '--no-requeue','-J','q3_'+key,'-o','slurm-%j.out','/cfs/software/slurm/session.sbatch','bash','reproduction/u10_branch/q1_3e18.sh',key]
    recd=dict(key=key,command=cmd,time=datetime.datetime.now().astimezone().isoformat(),
        git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        files=config(key)['sources'],environment='llmenv + .venv, BF16 H100 SDPA torch.compile')
    msg=subprocess.check_output(cmd,cwd=ROOT,text=True).strip()
    jid=re.fullmatch(r'Submitted batch job (\d+)',msg).group(1)
    recd['log']=str(ROOT/f'slurm-{jid}.out')
    jobs[jid]=recd;atomic_json(path,jobs)
    with (OUT/'jobs.txt').open('a') as f:print(recd['time'],recd['git'],recd['files'],recd['environment'],shlex.join(cmd),msg,recd['log'],sep='\n',file=f)
    print(msg,key,flush=True)

def backup(bulk,c,model,opt,i,b,snaps):
    from cycle_grid import runtime as rt
    try:
        SLOTS.mkdir(parents=True,exist_ok=True)
        with (SLOTS/'lock').open('a+') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            if any((SLOTS/k).is_dir() for k in CASES):return
            cap=int(os.getxattr(HOME,'ceph.quota.max_bytes'))
            used=int(os.getxattr(HOME,'ceph.dir.rbytes'))
            packs=[rt.pack_path(bulk,s) for s in rt.SPLITS]
            if cap-used<sum(p.stat().st_size for p in packs)+4350000000:return
            stage=Path(tempfile.mkdtemp(prefix='stage_'+os.environ['SLURM_JOB_ID']+'_',dir=SLOTS))
            try:
                for p in packs:shutil.copyfile(p,stage/p.name)
                rt.save_state(stage,model,opt,c,i,b,snaps)
                atomic_json(stage/'marker.json',dict(key=c['key'],completed=i,job=os.environ['SLURM_JOB_ID']))
                stage.rename(SLOTS/c['key'])
                print('BACKUP',i,b,flush=True)
            finally:
                if stage.is_dir():shutil.rmtree(stage)
    except OSError as err:print('Backup unavailable',err,flush=True)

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
    slot=SLOTS/c['key']
    if (slot/'marker.json').is_file():
        state=rt.saved_state(slot)
        assert state['identity']==c and state['completed']==read(slot/'marker.json')['completed']
        rt.restore(state,model,opt)
        snaps=state['snapshots'];done=len(snaps)
        assert done==state['completed'] and [r['role'] for r in snaps]==c['stages'][:done]
        del state
        for split in rt.SPLITS:shutil.copyfile(rt.pack_path(slot,split),rt.pack_path(bulk,split))
        rt.trim_pack(bulk,snaps)
        print('RESTORED',done)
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
        if rt.STOP:raise SystemExit(75)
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
        if i==round(c['epochs']*(.46 if c['key']=='formula' else .5)):backup(bulk,c,model,opt,i,b,snaps)
        if i==c['epochs'] or time.monotonic()-saved>=420:
            atomic_json(folder/'progress.json',dict(config=c,snapshots=snaps))
            saved=time.monotonic()
    atomic_json(folder/'complete.json',dict(config=c,snapshots=snaps))

def run(key):
    import torch
    from cim_fine import cim_select
    c=config(key);verify(c)
    job=os.environ['SLURM_JOB_ID']
    folder=OUT/key
    assert read(folder/'config.json')==c
    for k,v in c['data'].items():assert digest(data(U)/f'{k}.bin')==v['sha256']
    scratch=Path('/dev/shm')
    if shutil.disk_usage(scratch).free<16*2**30:scratch=Path(os.getenv('SLURM_TMPDIR') or '/tmp')
    assert shutil.disk_usage(scratch).free>=16*2**30
    with (folder/'lock').open('a+') as lock,patch.object(engine,'role',role),patch.object(q,'OUT',OUT):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (folder/'result.json').exists():return audit(c)
        attempt=Path(tempfile.mkdtemp(dir=folder,prefix='attempt_'+job+'_'))
        with tempfile.TemporaryDirectory(dir=scratch,prefix=f'q3_{job}_') as tmp:
            bulk=Path(tmp)
            train(c,attempt,bulk)
            seq=read(attempt/'complete.json')['snapshots']
            assert [s['role'] for s in seq]==c['stages']
            gc.collect();torch.cuda.empty_cache()
            # The fitter's time allowance starts with selection, after the 3e18 training pass.
            with patch.object(cim_select,'JOB_START',time.monotonic()):
                engine.score(c,attempt,bulk,seq)
            for name in ('complete.json','rows.json','result.json'):atomic_json(folder/name,read(attempt/name))
            r=audit(c)
            print('VERIFIED',key,r['calibration_nll'],r['validation_nll'],r['active'])
            slot=SLOTS/key
            if (slot/'marker.json').is_file() and read(slot/'marker.json')['key']==key:shutil.rmtree(slot)
if __name__=='__main__':
    if sys.argv[1] in ('plan','submit','retry'):
        plan()
        if sys.argv[1]!='plan':
            with (OUT/'submit.lock').open('a+') as f:
                fcntl.flock(f,fcntl.LOCK_EX)
                for k in sys.argv[2:] or CASES:submit(k,sys.argv[1]=='retry')
    else:run(sys.argv[1])
