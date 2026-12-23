"""D9 10M, archived q=1 schedule. Store predictions once per epoch and restartable states."""
import gc, os, sys, time, math, hashlib, signal, fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import q1_joint as q
from q1_joint import atomic_json,read,digest

ROOT=q.OUT.parent/'muon_q1'
PRE=ROOT/'prefix97'
BASE=q.OUT/'u10_d9_l140_w61_a85_y40'
MIN={'prefix97':0.95,'b80':0.8,'b90':0.9}

def beta(i,m):
    return .95-(.95-m)*max(0,i-97)/129

def plan(name):
    c=read(BASE/'config.json')
    assert c==q.config('u10',9,140,61,85,40)
    q.verify(c)
    q.audit(c)
    assert (c['warm'],c['first'],c['epochs'],c['decays'],c['reuse'])==(10,98,226,56,0)
    end=97 if name=='prefix97' else 226
    m=MIN[name]
    for i in range(227):
        ramp=max(0,((i-11)/215-.4)/.6)
        assert abs(beta(i,m)-(.95-(.95-m)*ramp))<1e-14
    return dict(c,beta_min=m,end=end,shared=97,code=digest(__file__),
                momentum=[beta(i,m) for i in range(1,end+1)])

def train(c,d):
    import torch,worker
    from cycle_grid import runtime as rt
    rt.check_sources(read(q.basepath(9)))
    assert worker.BATCH==c['batch']==30
    u,E=c['U'],c['E']
    data=q.data(u)
    rt.trainer.DATA,rt.trainer.E,rt.trainer.U=data,E,u
    rt.E,rt.U,rt.targets_at=E,u,lambda r:r//E*u+(r%E)*2048
    signal.signal(signal.SIGTERM,rt.request_stop)
    spec=dict(seed=c['seed'],depth=c['depth'],N=c['N'],wd=c['base_wd'],
              lr_multiplier=c['base_lr_multiplier'],transfer_epochs=c['transfer_epochs'])
    bundle=rt.build(spec,c['batch'])
    model,opt,compiled,loader=bundle
    group=dict(lr=c['lr'],wd=c['wd'])
    print('START',d,c['flops'],torch.cuda.get_device_name(),torch.__version__,torch.version.cuda)
    assert all(g['momentum']==.95 for g in opt.param_groups if g['kind']=='muon')
    adam=[g['betas'] for g in opt.param_groups if g['kind']=='adamw']
    done,snaps=-1,[]
    if rt.restart_pointer(d) or d!=PRE:
        src=d if rt.restart_pointer(d) else PRE
        state=rt.saved_state(src)
        done,snaps=state['completed'],state['snapshots']
        assert state['identity']==(c if src==d else plan('prefix97'))
        assert done==len(snaps) and rt.restart_pointer(src)['row']==c['leading']+done*E
        if d!=PRE:
            assert done>=97 and snaps[:97]==read(PRE/'complete.json')['snapshots']
        rt.restore(state,model,opt)
        assert len(opt.state)==len(state['optimizer']['state'])>0
        for p,v in state['model'].items():
            assert torch.equal(model.state_dict()[p].cpu(),v)
        loaded=opt.state_dict()
        for key,vals in state['optimizer']['state'].items():
            for k,v in vals.items():
                t=loaded['state'][key][k]
                assert torch.equal(t.cpu(),v) if torch.is_tensor(v) else t==v
        del state,loaded
        print('RESTORED AND VERIFIED',src,done,len(opt.state))
    rt.trim_pack(d,snaps if d==PRE else snaps[97:])
    tokens=torch.as_tensor(loader.tokens.astype(np.int64),device='cuda')
    pad=E*2048-len(tokens)
    y=torch.nn.functional.pad(tokens,(0,pad),value=-100).view(-1,2048)
    x=torch.nn.functional.pad(tokens[:-1],(1,pad),value=50256).view(-1,2048)
    def get(ids):
        ix=torch.tensor(ids,device='cuda')
        return x[ix],y[ix]
    ids=[0,1,4567,E-1]
    assert all(torch.equal(a,b) for a,b in zip(get(ids),loader.get(ids)))
    loader.get=get
    splits={}
    for s in rt.SPLITS:
        z=torch.as_tensor(np.fromfile(data/f'{s}.bin',dtype=np.uint16).astype(np.int64),device='cuda')
        n=(len(z)-1)//2048*2048
        splits[s]=(z[:n].view(-1,2048),z[1:n+1].view(-1,2048))
    @torch.no_grad()
    def evaluate(s):
        a,b=splits[s]
        model.eval()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            out=[-compiled(a[j:j+30],b[j:j+30],reduction='none').float().flatten() for j in range(0,len(a),30)]
        model.train()
        z=torch.cat(out).cpu().numpy()
        assert len(z)==a.numel() and np.isfinite(z).all()
        frame=rt.compress(z)
        with rt.pack_path(d,s).open('ab') as f:
            off=f.tell()
            f.write(frame)
        return dict(nll=float(-z.mean(dtype=np.float64)),tokens=len(z),bytes=len(frame),offset=off,sha256=hashlib.sha256(z).hexdigest())
    for i in range(done+1,c['end']+1):
        a=0 if not i else c['leading']+(i-1)*E
        b=c['leading']+i*E
        steps=0 if not i else math.ceil(c['leading']/240)+(i-1)*math.ceil(E/240)
        stage=q.role(c,i)
        mu=beta(i,c['beta_min'])
        mg=[g for g in opt.param_groups if g['kind']=='muon']
        assert mg and all(g['beta2']==.95 for g in mg)
        assert [g['betas'] for g in opt.param_groups if g['kind']=='adamw']==adam
        for g in mg:
            g['momentum']=mu
        loss=worker.segment(bundle,a,b,group,steps,branch=stage=='decay')
        assert abs(opt._muon_momentum_t.item()-mu)<1e-7
        updates=steps+math.ceil((b-a)/240)
        assert {v['step'] for v in opt.state.values() if 'step' in v}=={updates}
        if not i:continue
        row=dict(anchor=i,role=stage,train_nll=loss,job=os.environ['SLURM_JOB_ID'],momentum=mu,updates=updates)
        row.update({s:evaluate(s) for s in rt.SPLITS})
        snaps.append(row)
        print('EPOCH',i,stage,mu,row['calib']['nll'],row['val']['nll'],round(time.time()))
        if i%20==0 or i==c['end'] or rt.STOP:
            rt.save_state(d,model,opt,c,i,b,snaps)
            atomic_json(d/'progress.json',dict(config=c,snapshots=snaps))
    assert len(snaps)==c['end']
    atomic_json(d/'complete.json',dict(config=c,snapshots=snaps))

def main(name):
    c=plan(name)
    print(name,c['peak_lr'],c['peak_wd'],c['momentum'][96:98],c['momentum'][-1])
    if len(sys.argv)>2 and sys.argv[2]=='plan':return
    assert os.environ['SLURM_JOB_ID']
    for s,h in c['data'].items():assert digest(q.data(c['U'])/f'{s}.bin')==h['sha256']
    d=ROOT/name
    d.mkdir(parents=True,exist_ok=True)
    with (d/'lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (d/'config.json').exists():assert c==read(d/'config.json')
        else:atomic_json(d/'config.json',c)
        if not (d/'complete.json').exists():train(c,d)
        seq=read(d/'complete.json')['snapshots']
        assert [s['anchor'] for s in seq]==list(range(1,c['end']+1))
        assert [s['momentum'] for s in seq]==c['momentum']
        assert [s['role'] for s in seq]==c['stages'][:c['end']]
        assert all(s['calib']['tokens']==2097152 and s['val']['tokens']==9998336 for s in seq)
        if d==PRE:return
        import torch
        from cycle_grid import runtime as rt
        gc.collect()
        torch.cuda.empty_cache()
        original=rt.read_snapshot
        def fetch(path,s,row):
            return original(PRE if row['anchor']<=97 else path,s,row)
        if not (d/'result.json').exists():
            with patch.object(rt,'read_snapshot',fetch),patch.object(q.engine,'role',q.role):
                q.engine.score(c,d,d,seq)
        r=read(d/'result.json')
        assert r['config']==c and r['gap']<=1e-7 and len(r['weights'])==226
        assert abs(np.mean(read(d/'rows.json'))-r['validation_nll'])<1e-9
        print('VERIFIED',name,r['validation_nll'],r['active'])

if __name__=='__main__':main(sys.argv[1])
