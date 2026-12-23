"""D9 serial continuation. Redistribute the removed warmup in units of exact training rows."""
import os,sys,math,signal,hashlib,time,gc,fcntl
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch
import numpy as np
import q1_joint as q
from q1_joint import digest,read,atomic_json
from q1_reset import segments
from tune import ramp
OUT=q.OUT.parent/'serial97'
def plan():
    h=q.config('half',9,115,82,90,35)
    q.verify(h)
    assert read(q.OUT.parent/'q1_pair/seed0/complete.json')['config']==dict(h,key='seed0')
    E=h['E']
    batches=list(segments(h))
    off=batches[199][1]
    assert len(batches)==2376 and off==46472 and off%2==0
    target=h['rows']+off//2
    n,rest=divmod(target-off,E)
    assert (n,rest)==(108,1784)
    rf,rem=divmod(h['flops'],h['rows'])
    assert not rem
    stages=[]; mus=[]; cum=Fraction(0);count=0
    for j in range(n):
        f=max(0,(Fraction(j,n-1)-Fraction(35,100))/Fraction(65,100))
        cum+=Fraction(9,10)*f
        decay=cum>count
        count+=decay
        stages.append('decay' if decay else 'stable')
        beta=ramp(dict(warm=0,epochs=n,y=.35),j+1,.97)
        assert abs(beta-(.95+.02*float(f)))<1e-12
        mus.append(beta)
    assert mus[-1]==.97 and mus[0]==.95 and count==math.ceil(cum)
    # First 200 steps match the previous full113 seed 0 batches exactly.
    seq=[]; steps=0; total=0; epochs=0
    def add(seed,a,b,role,mu,anchor):
        nonlocal steps,total,epochs
        cnt=math.ceil((b-a)/240)
        steps+=cnt; total+=b-a
        if anchor:epochs+=1
        seq.append(dict(seed=seed,begin=a,end=b,role=role,mu=mu,anchor=epochs if anchor else 0,
                        steps=steps,n=cnt,rows=total))
    add(0,0,h['leading'],'prefix',.95,False)
    a=h['leading']
    while a+E<=off:
        add(0,a,a+E,'prefix',.95,True)
        a+=E
    add(0,a,off,'prefix',.95,False)
    assert steps==200 and epochs==9
    assert [(k,min(k+240,s['end'])) for s in seq for k in range(s['begin'],s['end'],240)]==batches[:200]
    for seed in (0,1):
        add(seed,off,off+rest,'stable',.95,False)
        for j in range(n):
            a=off+rest+j*E
            add(seed,a,a+E,stages[j],mus[j],True)
        assert steps==200+(seed+1)*2276
    assert steps==4752 and total==2*h['rows'] and epochs==225
    assert [sum(s['end']-s['begin'] for s in seq if s['seed']==k) for k in (0,1)]==[h['rows']+off//2,h['rows']-off//2]
    assert all(s['end']-s['begin']==E for s in seq if s['anchor'])
    assert [s['end'] for s in seq if s['seed']==0][-1]==seq[-1]['end']==target
    return dict(key='serial97',half_recipe=h,U=h['U'],N=h['N'],depth=9,reuse=0,epochs=epochs,
                stages=[s['role'] for s in seq if s['anchor']],segments=seq,updates=steps,rows=total,
                join_epoch=117,zero_step=2477,row_flops=rf,removed_rows=off,extra_per_part=off//2,
                flops=total*rf,seed_order=[0,1],decays_per_part=count,driver=digest(__file__),
                first_rising=stages.index('decay')+1)
def train(config):
    import torch,worker
    from cycle_grid import runtime as rt
    c=config['half_recipe']
    rt.check_sources(read(q.basepath(9)))
    assert worker.BATCH==c['batch']==30
    u,E=c['U'],c['E']
    data=q.data(u)
    rt.trainer.DATA,rt.trainer.E,rt.trainer.U=data,E,u
    rt.E,rt.U,rt.targets_at=E,u,lambda r:r//E*u+(r%E)*2048
    signal.signal(signal.SIGTERM,rt.request_stop)
    spec=dict(seed=0,depth=9,N=c['N'],wd=c['base_wd'],lr_multiplier=c['base_lr_multiplier'],transfer_epochs=c['transfer_epochs'])
    bundle=rt.build(spec,c['batch'])
    model,opt,compiled,loader=bundle
    group=dict(lr=c['lr'],wd=c['wd'])
    snaps=[];done=0;calls=0;trace=[]
    print('START',config['flops'],c['peak_lr'],c['peak_wd'],torch.cuda.get_device_name(),torch.__version__)
    if rt.restart_pointer(OUT):
        state=rt.saved_state(OUT)
        assert state['identity']==config
        rt.restore(state,model,opt)
        snaps=state['snapshots'];done=state['completed']
        assert done==len(snaps) and snaps[-1]['anchor']==done
        calls=snaps[-1]['updates']
        trace=read(OUT/'step_trace.json')[:calls]
        assert len(trace)==calls and {v['step'] for v in opt.state.values() if 'step' in v}=={calls}
        del state
        print('RESUMED',done,calls)
    rt.trim_pack(OUT,snaps)
    muon=[g for g in opt.param_groups if g['kind']=='muon']
    adam=[g for g in opt.param_groups if g['kind']=='adamw']
    betas=[g['betas'] for g in adam]
    assert len(muon)==4 and adam
    def pre(optimizer,args,kwargs):
        nonlocal calls
        calls+=1
        assert all(g['momentum']==seg['mu'] and g['beta2']==.95 for g in muon)
        assert [g['betas'] for g in adam]==betas
        if calls==config['zero_step']:
            assert {v['step'] for v in optimizer.state.values() if 'step' in v}=={2476}
            assert sum('second_momentum_buffer' in v for v in optimizer.state.values())==4
            assert sum('exp_avg_sq' in v for v in optimizer.state.values())==9
            assert loader.seed==1
            for g in muon:g['momentum']=0.
            print('JOIN STATE VERIFIED',calls,len(optimizer.state),loader.seed)
        if seg['role']!='decay':
            factor=min(1.,calls/200)
            for g in optimizer.param_groups:
                assert math.isclose(g['lr'],g['initial_lr']*group['lr']*factor,rel_tol=1e-10)
                assert math.isclose(g['weight_decay'],g['initial_wd']*group['wd']*.85*factor,rel_tol=1e-10)
    def post(optimizer,args,kwargs):
        m=optimizer._muon_momentum_t.item()
        assert abs(m-(0. if calls==config['zero_step'] else seg['mu']))<1e-7
        assert {v['step'] for v in optimizer.state.values() if 'step' in v}=={calls}
        g=muon[0]
        trace.append(dict(update=calls,part=1+seg['seed'],muon=m,lr_fraction=g['lr']/(g['initial_lr']*group['lr']),
                          wd_fraction=g['weight_decay']/(g['initial_wd']*group['wd']),role=seg['role']))
        if calls in (1,200,201,2476,2477,2478,4752): print('TRACE',trace[-1])
        for g in muon:g['momentum']=seg['mu']
    opt.register_step_pre_hook(pre)
    opt.register_step_post_hook(post)
    # Preserve the original stream of shuffled rows but keep the small corpus on device.
    bulk=OUT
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
        raw=np.memmap(data/f'{split}.bin',dtype=np.uint16,mode='r')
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
    for seg in config['segments']:
        if seg['steps']<=calls:continue
        assert calls==seg['steps']-seg['n']
        if loader.seed!=seg['seed']:
            assert seg['seed']==1 and calls>=2476
            loader.seed=1
            loader.epoch=-1
            loader.perm=None
            assert loader.ids(seg['begin'],1)==rt.trainer.Rows(1).ids(seg['begin'],1)
        for g in muon:g['momentum']=seg['mu']
        loss=worker.segment(bundle,seg['begin'],seg['end'],group,calls,branch=seg['role']=='decay')
        assert calls==seg['steps']
        i=seg['anchor']
        if not i:continue
        row=dict(anchor=i,role=seg['role'],momentum=seg['mu'],updates=calls,rows=seg['rows'],part=seg['seed']+1,
                 job=os.environ['SLURM_JOB_ID'],train_nll=loss,calib=evaluate('calib'),val=evaluate('val'))
        snaps.append(row)
        print('EPOCH',i,row['part'],row['role'],round(seg['mu'],7),calls,row['calib']['nll'],row['val']['nll'])
        if i%20==0 or i in (117,225) or rt.STOP:
            atomic_json(OUT/'step_trace.json',trace)
            rt.save_state(OUT,model,opt,config,i,seg['rows'],snaps)
            atomic_json(OUT/'progress.json',dict(config=config,snapshots=snaps))
            if i==117:
                # Retain this checkpoint independently of rotating slots, without copying the file.
                idx=rt.restart_pointer(OUT)
                file=OUT/'work'/f"restart_{idx['slot']}.pt"
                join=OUT/'join.pt'
                import shutil
                shutil.copyfile(file,OUT/'join.copy')
                (OUT/'join.copy').replace(join)
                assert join.stat().st_size==file.stat().st_size
                print('JOIN CHECKPOINT',calls,join.stat().st_size)
    assert len(snaps)==225 and len(trace)==4752 and [s['update'] for s in trace if s['muon']==0.]==[2477]
    atomic_json(OUT/'complete.json',dict(config=config,snapshots=snaps))
def run(c):
    import torch
    from cycle_grid import runtime as rt
    for k,h in c['half_recipe']['data'].items():assert digest(q.data(c['U'])/f'{k}.bin')==h['sha256']
    if not (OUT/'complete.json').exists():
        train(c)
        gc.collect()
        torch.cuda.empty_cache()
    seq=read(OUT/'complete.json')['snapshots']
    assert len(seq)==225 and [s['role'] for s in seq]==c['stages']
    assert [s['updates'] for s in seq if s['part']==1][-1]==2476
    state=torch.load(OUT/'join.pt',map_location='cpu',weights_only=False)
    assert state['identity']==c and state['completed']==117 and state['snapshots']==seq[:117]
    assert {v['step'] for v in state['optimizer']['state'].values() if 'step' in v}=={2476}
    del state
    with patch.object(q.engine,'role',q.role):
        if not (OUT/'result.json').exists():q.engine.score(c,OUT,OUT,seq)
    r=read(OUT/'result.json')
    assert r['config']==c and len(r['weights'])==225 and r['gap']<=1e-7
    assert abs(np.mean(read(OUT/'rows.json'))-r['validation_nll'])<1e-9
    print('SERIAL97 VERIFIED',r['validation_nll'],c['updates'],c['flops'])
if __name__=='__main__':
    c=plan()
    print('PLAN',c['flops'],c['updates'],c['decays_per_part'],c['first_rising'],c['epochs'])
    for s in c['segments']:
        if not s['anchor'] or s['anchor'] in (1,9,10,117,118,225):print(s)
    if 'plan' in sys.argv:sys.exit(0)
    assert os.environ['SLURM_JOB_ID']
    with (OUT/'lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'config.json').exists():assert read(OUT/'config.json')==c
        else:atomic_json(OUT/'config.json',c)
        run(c)
