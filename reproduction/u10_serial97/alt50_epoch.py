"""Resume serial97 step 2476, then 54 stable/decay pairs at fixed Muon 0.97 except updates 2477 through 2505."""
import os,sys,math,signal,hashlib,time,gc,fcntl
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch
import numpy as np
import q1_joint as q
from q1_joint import digest,read,atomic_json
from q1_reset import segments
from tune import ramp
import serial97 as parent
BASE=parent.OUT
OUT=BASE.parent/'serial97_alt50_epoch'
def plan():
    c=parent.plan()
    assert read(BASE/'config.json')==c
    assert (BASE/'join.pt').stat().st_size>10**9
    second=[s for s in c['segments'] if s['seed']==1]
    assert second[0]['anchor']==0 and second[0]['n']==8
    assert len(second)==109 and len(c['stages'])==225
    for i,s in enumerate(second):
        s['mu']=0. if i<2 else .97
        s['role']='decay' if i>0 and i%2==0 else 'stable'
        if i:
            assert s['n']==21 and s['anchor']==117+i
            c['stages'][s['anchor']-1]=s['role']
    assert c['stages'][117:]==['stable','decay']*54
    assert second[1]['steps']==2505 and second[2]['steps']==2526
    assert c['segments'][:len(c['segments'])-109]==read(BASE/'config.json')['segments'][:-109]
    assert c['updates']==4752 and c['flops']==999998789114658816
    c.update(key='serial97_alt50_epoch',shared=117,shared_steps=2476,source_driver=c['driver'],
        driver=digest(__file__),q2=0,A2=.5,y2=None,second_beta=.97,second_warmup=0,
        first_stable_steps=29,zero_last_step=2505,zero_count=29,decays_per_part=[32,54],second_start='stable')
    return c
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
    resume=bool(rt.restart_pointer(OUT))
    state=rt.saved_state(OUT) if resume else torch.load(BASE/'join.pt',map_location='cpu',weights_only=False)
    assert state['identity']==(config if resume else parent.plan())
    if not resume:
        assert state['completed']==117 and state['snapshots']==read(BASE/'progress.json')['snapshots'][:117]
    rt.restore(state,model,opt)
    snaps=state['snapshots'];done=state['completed']
    assert done==len(snaps) and snaps[-1]['anchor']==done
    calls=snaps[-1]['updates']
    trace=read((OUT if resume else BASE)/'step_trace.json')[:calls]
    assert len(trace)==calls and {v['step'] for v in opt.state.values() if 'step' in v}=={calls}
    del state
    print('RESUMED',done,calls)
    rt.trim_pack(OUT,snaps[117:])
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
        assert abs(m-(0. if config['zero_step']<=calls<=config['zero_last_step'] else seg['mu']))<1e-7
        assert {v['step'] for v in optimizer.state.values() if 'step' in v}=={calls}
        g=muon[0]
        trace.append(dict(update=calls,part=1+seg['seed'],muon=m,lr_fraction=g['lr']/(g['initial_lr']*group['lr']),
                          wd_fraction=g['weight_decay']/(g['initial_wd']*group['wd']),role=seg['role']))
        if calls in (1,200,201,2476,2477,2478,2484,2485,2505,2506,4752): print('TRACE',trace[-1])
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
    assert len(snaps)==225 and len(trace)==4752 and [s['update'] for s in trace if s['muon']==0.]==list(range(2477,2506))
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
    state=torch.load(BASE/'join.pt',map_location='cpu',weights_only=False)
    assert state['identity']==parent.plan() and state['completed']==117 and state['snapshots']==seq[:117]
    assert {v['step'] for v in state['optimizer']['state'].values() if 'step' in v}=={2476}
    del state
    trace=read(OUT/'step_trace.json')
    assert trace[:2476]==read(BASE/'step_trace.json')[:2476]
    assert all(t['muon']==0. for t in trace[2476:2505]) and all(abs(t['muon']-.97)<1e-7 for t in trace[2505:])
    assert [t['role'] for t in trace[2476:]]==['stable']*8+(['stable']*21+['decay']*21)*54
    assert all(abs(t['lr_fraction']-1)<1e-10 for t in trace[2476:2505])
    assert seq[:117]==read(BASE/'progress.json')['snapshots'][:117]
    get=rt.read_snapshot
    def fetch(folder,split,snap):
        return get(BASE if snap['anchor']<=117 else OUT,split,snap)
    with patch.object(rt,'read_snapshot',fetch),patch.object(q.engine,'role',q.role):
        if not (OUT/'result.json').exists():q.engine.score(c,OUT,OUT,seq)
    r=read(OUT/'result.json')
    assert r['config']==c and len(r['weights'])==225 and r['gap']<=1e-7
    assert abs(np.mean(read(OUT/'rows.json'))-r['validation_nll'])<1e-9
    print('EPOCH50 VERIFIED',r['validation_nll'],c['updates'],c['flops'])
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
