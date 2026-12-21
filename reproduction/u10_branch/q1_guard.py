"""Guard the long D10 rerun with one temporary, resumable off-node checkpoint."""
from q1_joint import *
import q1_joint as q
import q1_extra
from cycle_grid import runtime as rt
import torch

SLOT=Path('/cfs/homes/xcyle/project_artifacts/q1_d10_restart')
def persist(bulk,c,model,opt,i,b,snaps):
    try:
        cap=int(os.getxattr('/cfs/homes/xcyle','ceph.quota.max_bytes'))
        used=int(os.getxattr('/cfs/homes/xcyle','ceph.dir.rbytes'))
        packs=[rt.pack_path(bulk,s) for s in rt.SPLITS]
        if cap-used < sum(x.stat().st_size for x in packs)+3600000000:
            print('No spare space for backup',flush=True)
            return
        SLOT.parent.mkdir(exist_ok=True)
        stage=Path(tempfile.mkdtemp(prefix='q1_d10_'+os.environ['SLURM_JOB_ID']+'_',dir=SLOT.parent))
        try:
            for p in packs:shutil.copyfile(p,stage/p.name)
            rt.save_state(stage,model,opt,c,i,b,snaps)
            atomic_json(stage/'marker.json',dict(key=c['key'],completed=i,job=os.environ['SLURM_JOB_ID']))
            stage.rename(SLOT)
            print('BACKUP',i,b,flush=True)
        finally:
            if stage.is_dir():shutil.rmtree(stage)
    except OSError as err:
        print('Backup unavailable',err,flush=True)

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
    assert not c['reuse'] and c['key']=='double_d10_l115_w85_a90_y35'
    if SLOT.exists():
        state=rt.saved_state(SLOT)
        assert state['identity']==c and state['completed']==85
        rt.restore(state,model,opt)
        snaps=state['snapshots'];done=len(snaps)
        assert done==85 and [r['role'] for r in snaps]==c['stages'][:done]
        del state
        for split in rt.SPLITS:shutil.copyfile(rt.pack_path(SLOT,split),rt.pack_path(bulk,split))
        rt.trim_pack(bulk,snaps)
        print('RESTORED',done)
        for r in snaps:print('EPOCH',r['anchor'],c['epochs'],r['role'],r['calib']['nll'],round(time.time()))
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
        if i==85:persist(bulk,c,model,opt,i,b,snaps)
        if i==c['epochs'] or time.monotonic()-saved>=420:
            atomic_json(folder/'progress.json',dict(config=c,snapshots=snaps))
            saved=time.monotonic()
    atomic_json(folder/'complete.json',dict(config=c,snapshots=snaps))


if __name__=='__main__':
    q.train=train
    key=sys.argv[1]
    assert key=='double_d10_l115_w85_a90_y35'
    q.run(key)
    if SLOT.exists() and read(SLOT/'marker.json')['key']==key:
        # Only remove this runner's temporary checkpoint after all results pass audit.
        audit(read(OUT/key/'config.json'))
        shutil.rmtree(SLOT)
