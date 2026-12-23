"""Keep full optimizer history and change only the first Muon update in the new warmup."""
import hashlib
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from q1_joint import read, data, basepath, role, atomic_json


def train(c,folder,bulk,checkpoint_every=20,*,prefix):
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
    assert not c['reuse']
    if rt.restart_pointer(bulk):
        state=rt.saved_state(bulk)
        assert state['identity']==c
        rt.restore(state,model,opt)
        snaps=state['snapshots']
        done=state['completed']
        assert len(snaps)==done and [s['role'] for s in snaps]==c['stages'][:done]
        del state
        print('RESTORED',done)
    else:
        state=rt.saved_state(prefix)
        assert state['identity']==read(prefix/'complete.json')['config']
        assert state['completed']==113 and state['snapshots']==read(prefix/'complete.json')['snapshots']
        assert loader.seed==1 and c['row_offset']==0 and c['warmup_steps']==200
        rt.restore(state,model,opt)
        assert all(torch.equal(v.cpu(),state['model'][k]) for k,v in model.state_dict().items())
        loaded=opt.state_dict()
        assert loaded['param_groups']==state['optimizer']['param_groups']
        assert set(loaded['state'])==set(state['optimizer']['state'])
        for key,items in state['optimizer']['state'].items():
            for k,v in items.items():
                actual=loaded['state'][key][k]
                assert torch.equal(actual.cpu(),v) if torch.is_tensor(v) else actual==v
        assert {v['step'] for v in opt.state.values() if 'step' in v}=={2376}
        assert sum('second_momentum_buffer' in v and 'momentum_buffer' in v for v in opt.state.values())==4
        assert sum('exp_avg_sq' in v and 'exp_avg' in v for v in opt.state.values())==9
        print('COMPLETE STATE VERIFIED',state['completed'],len(opt.state),loader.seed)
        del state,loaded
    calls=0 if done<0 else snaps[-1]['local_updates']
    assert {v['step'] for v in opt.state.values() if 'step' in v}=={2376+calls}
    muon=[g for g in opt.param_groups if g['kind']=='muon']
    adam=[g for g in opt.param_groups if g['kind']=='adamw']
    betas=[g['betas'] for g in adam]
    assert muon and adam and all(g['momentum']==g['beta2']==.95 for g in muon)
    warm=[]
    def pre(optimizer,args,kwargs):
        nonlocal calls
        calls+=1
        assert [g['betas'] for g in adam]==betas
        assert all(g['momentum']==.95 and g['beta2']==.95 for g in muon)
        if calls==1:
            for g in muon:g['momentum']=0.
        if calls<=201:
            factor=min(1.,calls/200)
            for g in optimizer.param_groups:
                assert math.isclose(g['lr'],g['initial_lr']*group['lr']*factor,rel_tol=1e-10)
                assert math.isclose(g['weight_decay'],g['initial_wd']*group['wd']*.85*factor,rel_tol=1e-10)
    def post(optimizer,args,kwargs):
        value=optimizer._muon_momentum_t.item()
        assert abs(value-(0. if calls==1 else .95))<1e-7
        assert {v['step'] for v in optimizer.state.values() if 'step' in v}=={2376+calls}
        if calls<=201:
            warm.append(dict(local=calls,global_step=2376+calls,muon=value,lr_fraction=min(1.,calls/200)))
            if calls in [1,2,200,201]:print('STEP AUDIT',warm[-1])
            if calls==201:
                atomic_json(folder/'boundary.json',dict(steps=warm,optimizer_states=len(optimizer.state),
                    data_seed=loader.seed,source=c['checkpoint'],initial_adam_step=2376))
        for g in muon:g['momentum']=.95
    opt.register_step_pre_hook(pre)
    opt.register_step_post_hook(post)
    rt.trim_pack(bulk,snaps)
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
    for i in range(done+1,c['epochs']+1):
        if rt.STOP:raise SystemExit(75)
        a=0 if not i else c['leading']+(i-1)*E
        b=c['leading']+i*E
        stage=role(c,i)
        steps=0 if not i else math.ceil(c['leading']/240)+(i-1)*math.ceil(E/240)
        a+=c['row_offset']
        b+=c['row_offset']
        if a==b:
            assert i==0 and c['leading']==0 and c['warmup_steps']==0
            continue
        assert all(g['momentum']==.95 and g['beta2']==.95 for g in opt.param_groups if g['kind']=='muon')
        # start with a saturated ramp only for the second, prefix-free part
        eff=steps if c['warmup_steps'] else 200+steps
        loss=worker.segment(bundle,a,b,group,eff,branch=stage=='decay')
        local=steps+math.ceil((b-a)/240)
        assert {v['step'] for v in opt.state.values() if 'step' in v}=={2376+local} and calls==local
        assert abs(opt._muon_momentum_t.item()-.95)<1e-7
        if not steps:
            assert not c['warmup_steps'] or i==0
            assert c['warmup_steps'] or (i==1 and stage=='decay')
            end_factor=local/200 if c['warmup_steps'] else .08
            assert all(math.isclose(g['lr'],g['initial_lr']*group['lr']*end_factor,rel_tol=1e-10) for g in opt.param_groups)
            print('FIRST SEGMENT',c['seed'],a,b,stage,c['warmup_steps'],local,end_factor)
        if i:
            row=dict(anchor=i,role=stage,train_nll=loss,job=os.environ['SLURM_JOB_ID'],momentum=.95,adam_step=2376+local,local_updates=local,seed=c['seed'])
            row['calib']=evaluate('calib')
            row['val']=evaluate('val')
            snaps.append(row)
            print('EPOCH',i,c['epochs'],stage,row['calib']['nll'],round(time.time()))
        if i and (i%checkpoint_every==0 or i==c['epochs'] or rt.STOP):
            rt.save_state(bulk,model,opt,c,i,b,snaps)
            atomic_json(folder/'progress.json',dict(config=c,snapshots=snaps))
    atomic_json(folder/'complete.json',dict(config=c,snapshots=snaps))
