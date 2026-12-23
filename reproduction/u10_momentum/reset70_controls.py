"""Compare intact optimizer vs one zero-momentum Muon update from the very same epoch 161 state."""
import math,os,signal,sys,time,hashlib
from unittest.mock import patch
import numpy as np
import train as t
from train import PRE,read,q,digest,atomic_json
import reset70 as origin
from reset70 import ref,GRID

def schedule(i):
    assert i in (1,2)
    base,_,c=ref.schedule(1)
    assert read(GRID/base/'config.json')==c
    name=['keep161','zero3388'][i-1]
    return name,dict(c,control_code=digest(__file__),shared=161,source_run=origin.NAME,
        zero_step=3388 if i==2 else None,control=name)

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
        src=d if rt.restart_pointer(d) else origin.D/'before_reset'
        state=rt.saved_state(src)
        done,snaps=state['completed'],state['snapshots']
        assert state['identity']==(c if src==d else origin.schedule()[1])
        assert done==len(snaps) and rt.restart_pointer(src)['row']==c['leading']+done*E
        if d!=PRE:
            assert done>=161 and snaps[:97]==read(PRE/'complete.json')['snapshots']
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
    rt.trim_pack(d,snaps[161:])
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
        one_zero=(i==162 and c['zero_step']==3388)
        if i==162:
            assert steps==3387 and stage=='decay' and mu==.98
            assert {v['step'] for v in opt.state.values() if 'step' in v}=={steps}
            print('HISTORY INTACT',steps,origin.inventory(opt))
        if one_zero:
            sequence=[]
            step=opt.step
            def toggle():
                value=0. if not sequence else .98
                for g in mg:g['momentum']=value
                step()
                assert abs(opt._muon_momentum_t.item()-value)<1e-7
                sequence.append(value)
            with patch.object(opt,'step',toggle):
                loss=worker.segment(bundle,a,b,group,steps,branch=True)
            assert sequence==[0.]+[.98]*20
            print('ZERO STEP',steps+1,sequence)
        else:
            loss=worker.segment(bundle,a,b,group,steps,branch=stage=='decay')
        assert abs(opt._muon_momentum_t.item()-mu)<1e-7
        updates=steps+math.ceil((b-a)/240)
        assert {v['step'] for v in opt.state.values() if 'step' in v}=={updates}
        row=dict(optimizer_steps=updates,reset_before=False,first_step_beta=0. if one_zero else mu,anchor=i,role=stage,train_nll=loss,job=os.environ['SLURM_JOB_ID'],momentum=mu,updates=updates)
        row.update({s:evaluate(s) for s in rt.SPLITS})
        snaps.append(row)
        print('EPOCH',i,stage,mu,row['calib']['nll'],row['val']['nll'],round(time.time()))
        if i%20==0 or i==c['end'] or rt.STOP:
            rt.save_state(d,model,opt,c,i,b,snaps)
            atomic_json(d/'progress.json',dict(config=c,snapshots=snaps))
    assert len(snaps)==c['end']
    atomic_json(d/'complete.json',dict(config=c,snapshots=snaps))



if __name__=='__main__':
    if sys.argv[1]=='plan':
        for i in (1,2):
            k,c=schedule(i)
            print(k,c['shared'],c['zero_step'],c['momentum'][161])
        sys.exit(0)
    name,c=schedule(int(sys.argv[1]))
    from cycle_grid import runtime as rt
    assert rt.restart_pointer(origin.D/'before_reset')['update']==161
    original=rt.read_snapshot
    def fetch(path,s,row):
        return original(origin.D if 98<=row['anchor']<=161 else path,s,row)
    prefix97=origin.schedule()[0]
    def plan(k):
        if k=='prefix97':return prefix97
        assert k==name
        return c
    with patch.object(t,'ROOT',GRID),patch.object(t,'train',train),patch.object(t,'plan',plan),patch.object(rt,'read_snapshot',fetch):
        t.main(name)
    snaps=ref.verify(name,c)
    assert all(v['optimizer_steps']==v['updates'] and not v['reset_before'] for v in snaps[97:])
    assert [v['anchor'] for v in snaps if v.get('first_step_beta')==0.]==([162] if c['zero_step'] else [])
    print('CONTROL VERIFIED',name,snaps[-1]['optimizer_steps'])
