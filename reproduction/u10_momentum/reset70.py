"""D9 from epoch 97. Clear Muon and AdamW before the first epoch at x >= 0.70."""
from fractions import Fraction
from unittest.mock import patch
import math,os,signal,sys,time,hashlib
import numpy as np
import train as t
from train import PRE,read,q,digest,atomic_json
import prev_extra as ref
GRID=ref.GRID
NAME='s98_d98_reset70'
D=GRID/NAME

def schedule():
    base,prefix,c=ref.schedule(1)
    assert c==read(GRID/base/'config.json')
    z=(Fraction(str(c['y']))+1)/2
    x=lambda i:Fraction(i-c['warm']-1,c['epochs']-c['warm']-1)
    k=next(i for i in range(1,227) if x(i)>=z)
    assert z==Fraction(7,10) and k==162 and x(k-1)<z<x(k)
    assert c['momentum']==[.95]*97+[.98]*129 and c['stages'][160:162]==['stable','decay']
    return prefix,dict(c,reset_epoch=k,reset_z=float(z),reset_code=digest(__file__),
        reset_scope='all Muon and AdamW state incl AdamW step, no new warmup')

def inventory(opt):
    a=sum(set(v)=={'exp_avg','exp_avg_sq','step'} for v in opt.state.values())
    m=sum(set(v)=={'momentum_buffer','second_momentum_buffer'} for v in opt.state.values())
    assert a>0 and m>0 and a+m==len(opt.state)
    return dict(muon=m,adamw=a)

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
        assert state['identity']==(c if src==d else t.plan('prefix97'))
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
                actual=loaded['state'][key][k]
                assert torch.equal(actual.cpu(),v) if torch.is_tensor(v) else actual==v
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
        mu=c['momentum'][i-1]
        mg=[g for g in opt.param_groups if g['kind']=='muon']
        assert mg and all(g['beta2']==.95 for g in mg)
        assert [g['betas'] for g in opt.param_groups if g['kind']=='adamw']==adam
        for g in mg:
            g['momentum']=mu
        if i==c['reset_epoch']:
            assert steps==3387 and stage=='decay' and mu==.98
            assert {v['step'] for v in opt.state.values() if 'step' in v}=={steps}
            assert all(p.grad is None for p in model.parameters())
            sizes=inventory(opt)
            saved=d/'before_reset'
            saved.mkdir(exist_ok=True)
            rt.save_state(saved,model,opt,c,i-1,a,snaps)
            opt.state.clear()
            opt._adamw_step_t.zero_()
            assert not opt.state
            print('RESET ALL',i,steps,sizes,'empty',len(opt.state))
        loss=worker.segment(bundle,a,b,group,steps,branch=stage=='decay')
        assert abs(opt._muon_momentum_t.item()-mu)<1e-7
        updates=steps+math.ceil((b-a)/240)
        local=updates-(3387 if i>=c['reset_epoch'] else 0)
        assert {v['step'] for v in opt.state.values() if 'step' in v}=={local}
        if i==c['reset_epoch']:
            assert inventory(opt)==sizes and local==21
            print('REBUILT ALL',i,updates,local,sizes)
        if not i:continue
        row=dict(optimizer_steps=local,reset_before=i==c['reset_epoch'],anchor=i,role=stage,train_nll=loss,job=os.environ['SLURM_JOB_ID'],momentum=mu,updates=updates)
        row.update({s:evaluate(s) for s in rt.SPLITS})
        snaps.append(row)
        print('EPOCH',i,stage,mu,row['calib']['nll'],row['val']['nll'],round(time.time()))
        if i%20==0 or i==c['end'] or rt.STOP:
            rt.save_state(d,model,opt,c,i,b,snaps)
            atomic_json(d/'progress.json',dict(config=c,snapshots=snaps))
    assert len(snaps)==c['end']
    atomic_json(d/'complete.json',dict(config=c,snapshots=snaps))


if __name__=='__main__':
    pre,c=schedule()
    print('PLAN',NAME,c['reset_epoch'],c['reset_z'],c['reset_scope'])
    if 'plan' in sys.argv:sys.exit(0)
    def plan(k):return {'prefix97':pre,NAME:c}[k]
    with patch.object(t,'ROOT',GRID),patch.object(t,'train',train),patch.object(t,'plan',plan):
        t.main(NAME)
    snaps=ref.verify(NAME,c)
    assert [v['anchor'] for v in snaps if v.get('reset_before')]==[162]
    assert all(v['optimizer_steps']==v['updates']-(3387 if v['anchor']>=162 else 0) for v in snaps[97:])
    print('RESET VERIFIED',snaps[-1]['optimizer_steps'],snaps[-1]['updates'])
