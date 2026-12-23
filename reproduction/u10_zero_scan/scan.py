"""D9, step-local Muon overrides. Each probability mixture stays on one parent chain."""
from pathlib import Path
import fcntl,gc,os,sys,signal,time,hashlib,math
from unittest.mock import patch
import numpy as np
import train as t
from train import q,PRE,read,digest,atomic_json
import reset70 as origin
import reset70_controls as ctl
SRC=Path(__file__).resolve().parent
OUT=origin.GRID.parent.parent/'zero_scan'
REF=origin.GRID/'zero3388'
D161=origin.D/'before_reset'
def path(i):
    return OUT/f'trial{i:02d}'
def spec(i):
    return read(path(i)/'spec.json')
def source(spec):
    par,h=spec['source']
    if not par:
        assert h in (97,161)
        return (PRE if h==97 else D161)
    return path(par)/f'anchor{h}'
def parent_config(spec):
    par,h=spec['source']
    return read(path(par)/'config.json') if par else (t.plan('prefix97') if h==97 else origin.schedule()[1])
def step(e,k):
    assert 98<=e<=226 and 1<=k<=21
    return 6+21*(e-1)+k
def config(spec):
    _,base=ctl.schedule(2)
    assert base==read(REF/'config.json')
    assert base['momentum']==[.95]*97+[.98]*129 and base['zero_step']==3388
    events=spec['events']
    steps=[step(*pair) for pair in events]
    assert 1<=len(steps)<=2 and sorted(set(steps))==steps
    par,h=spec['source']
    assert 97<=h<226 and max(e for e,k in events)>h
    if not par:
        assert h in [97,161] and min(e for e,k in events)>h
    else:
        assert par<spec['trial']
        p=read(path(par)/'config.json')
        assert h in p['save'] and p['shared']<h
        assert [v for v in p['events'] if v[0]<=h]==[v for v in events if v[0]<=h]
    assert all(h<e<226 for e in spec['save'])
    clean={k:v for k,v in base.items() if k not in ['shared','source_run','zero_step','control','control_code']}
    return dict(clean,events=events,zero_steps=steps,shared=h,parent=par,save=spec['save'],trial=spec['trial'],scan_driver=digest(__file__))
def locations(c):
    # Map epoch -> path storing its original predictions (never average different trials).
    homes=[None]+[PRE]*97
    def fill(a):
        par,h=a['parent'],a['shared']
        if par:fill(read(path(par)/'config.json'))
        elif h==161:homes.extend([origin.D]*64)
        assert len(homes)>h
        del homes[h+1:]
        homes.extend([path(a['trial'])]*(226-h))
    fill(c)
    assert len(homes)==227
    return homes
def verify(c,d,s):
    assert len(s)==226 and s[:97]==read(PRE/'complete.json')['snapshots']
    if c['parent']:
        ancestor=path(c['parent'])
        data=ancestor/('complete.json' if (ancestor/'complete.json').exists() else 'progress.json')
        assert s[:c['shared']]==read(data)['snapshots'][:c['shared']]
    elif c['shared']==161:
        assert s[:161]==read(REF/'complete.json')['snapshots'][:161]
    assert [r['role'] for r in s]==c['stages'] and [r['momentum'] for r in s]==c['momentum']
    assert all(r['anchor']==i and r['updates']==6+21*i and r.get('optimizer_steps',r['updates'])==r['updates'] and not r.get('reset_before',False) for i,r in enumerate(s,1))
    assert [z for r in s for z in r.get('zero_steps',[])]==c['zero_steps']
    assert all(r['calib']['tokens']==2097152 and r['val']['tokens']==9998336 for r in s)
    for split in ('calib','val'):
        off=0
        for r in s[c['shared']:]:
            assert r[split]['offset']==off
            off+=r[split]['bytes']
        assert (d/f'{split}.f32.zst').stat().st_size==off
    for h in c['save']:
        assert read(d/f'anchor{h}/work/restart.json')['update']==h
def train(c,d,run):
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
        src=d if rt.restart_pointer(d) else source(run)
        state=rt.saved_state(src)
        done,snaps=state['completed'],state['snapshots']
        assert state['identity']==(c if src==d else parent_config(run))
        assert done==len(snaps) and rt.restart_pointer(src)['row']==c['leading']+done*E
        if d!=PRE:
            assert done>=c['shared'] and snaps[:97]==read(PRE/'complete.json')['snapshots']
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
        if src!=d:assert done==c['shared']
    rt.trim_pack(d,snaps[c['shared']:])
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
        assert {v['step'] for v in opt.state.values() if 'step' in v}=={steps}
        targets=[u for u in c['zero_steps'] if steps<u<=steps+21]
        if targets:
            print('INTACT',i,steps,origin.inventory(opt))
            trace=[]
            update=opt.step
            def toggle():
                current=steps+len(trace)+1
                v=0. if current in targets else .98
                for g in mg:g['momentum']=v
                update()
                assert abs(opt._muon_momentum_t.item()-v)<1e-7
                trace.append(v)
                for g in mg:g['momentum']=mu
            with patch.object(opt,'step',toggle):
                loss=worker.segment(bundle,a,b,group,steps,branch=stage=='decay')
            assert len(trace)==21 and [steps+j for j,v in enumerate(trace,1) if v==0]==targets
            print('ZERO VERIFIED',targets,trace)
        else:
            loss=worker.segment(bundle,a,b,group,steps,branch=stage=='decay')
        assert abs(opt._muon_momentum_t.item()-(0. if steps+21 in targets else mu))<1e-7
        assert all(g['momentum']==.98 for g in mg)
        updates=steps+math.ceil((b-a)/240)
        assert {v['step'] for v in opt.state.values() if 'step' in v}=={updates}
        row=dict(optimizer_steps=updates,reset_before=False,zero_steps=targets,anchor=i,role=stage,train_nll=loss,job=os.environ['SLURM_JOB_ID'],momentum=mu,updates=updates)
        row.update({s:evaluate(s) for s in rt.SPLITS})
        snaps.append(row)
        print('EPOCH',i,stage,mu,row['calib']['nll'],row['val']['nll'],round(time.time()))
        if i in c['save']:
            folder=d/f'anchor{i}'
            folder.mkdir(exist_ok=True)
            rt.save_state(folder,model,opt,c,i,b,snaps)
            atomic_json(d/'progress.json',dict(config=c,snapshots=snaps))
        if i%20==0 or i==c['end'] or rt.STOP:
            rt.save_state(d,model,opt,c,i,b,snaps)
            atomic_json(d/'progress.json',dict(config=c,snapshots=snaps))
    assert len(snaps)==c['end']
    atomic_json(d/'complete.json',dict(config=c,snapshots=snaps))



def execute(i):
    import torch
    from cycle_grid import runtime as rt
    d=path(i)
    run=spec(i)
    c=config(run)
    assert c==read(d/'config.json')
    for s,h in c['data'].items():assert digest(q.data(c['U'])/f'{s}.bin')==h['sha256']
    print('PLAN',i,run,c['zero_steps'],c['flops'])
    with (d/'lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (d/'complete.json').exists():train(c,d,run)
        rec=read(d/'complete.json')
        assert rec['config']==c
        seq=rec['snapshots']
        verify(c,d,seq)
        gc.collect()
        torch.cuda.empty_cache()
        original=rt.read_snapshot
        homes=locations(c)
        def fetch(folder,s,row):
            return original(homes[row['anchor']],s,row)
        if not (d/'result.json').exists():
            with patch.object(rt,'read_snapshot',fetch),patch.object(q.engine,'role',q.role):
                q.engine.score(c,d,d,seq)
        r=read(d/'result.json')
        assert r['config']==c and len(r['weights'])==226 and r['gap']<=1e-7
        assert abs(np.mean(read(d/'rows.json'))-r['validation_nll'])<1e-9
        print('SCAN AUDITED',i,c['events'],c['zero_steps'],r['calibration_nll'],r['validation_nll'])
if __name__=='__main__':
    assert os.environ['SLURM_JOB_ID']
    execute(int(sys.argv[1]))
