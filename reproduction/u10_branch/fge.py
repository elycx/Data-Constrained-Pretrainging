"""40% stable prefix then 68 consecutive one-down / one-up cycles."""
import fcntl, gc, os, sys
from pathlib import Path
from unittest.mock import patch
import period_starts as src
from period_starts import read, atomic_json, digest, engine, SPEC

root=src.DEST/'fge'
storage=root/'storage'
base=src.trials['40']
E=SPEC['rows_per_epoch']
start=base['start']
limit=base['epochs']
tag=digest(Path(__file__))
pre=dict(base,key='fge_prefix90',epochs=start,n=0,m=0,experiment=tag,
         flops=(SPEC['leading']+start*E)*SPEC['arch']['row_flops'])
cfg=dict(base,key='fge40_d1_u1',reuse=start,n=1,m=0,up=1,experiment=tag,lr_floor=.08,wd_floor=.70)
def phase(c,i):
    if i<=start:return 'prefix'
    return 'decay' if (i-start)%2 else 'rise'

def rates(up,offset):
    # Use the existing decay schedule and its reflection on the ascent.
    f=(offset-240)/(E-240)
    if up:f=1.-f
    return 1.-.92*f,.70+.30*f

def verify():
    src.check()
    assert (E,start,limit,cfg['flops'])==(4883,90,226,999999694280982528)
    plan=read(src.DEST/'prefix/work/restart.json')
    assert plan['update']==68 and (src.DEST/'prefix/work'/f"restart_{plan['slot']}.pt").stat().st_size>10**9
    assert [phase(cfg,i) for i in range(1,227)]==['prefix']*90+['decay','rise']*68
    trace=[]
    for up in (False,True):
        points=[rates(up,min(a+240,E)) for a in range(0,E,240)]
        assert len(points)==21
        assert all((b[0]>a[0])==up and (b[1]<a[1])==up for a,b in zip(points,points[1:]))
        assert all(.08<=lr+1e-12<=1.000001 and .7<=wd<=1 for lr,wd in points)
        trace.append([list(v) for v in points])
    assert trace[0][-1]==trace[1][0] and trace[1][-1]==trace[0][0]
    obj=dict(pre=pre,config=cfg,relative_lr_wd=trace,source=str(src.DEST/'prefix'))
    if (root/'plan.json').exists():assert read(root/'plan.json')==obj
    else:
        assert sys.argv[1]=='plan'
        storage.mkdir(parents=True,exist_ok=True)
        atomic_json(root/'plan.json',obj)

def segment_fn(worker):
    original=worker.segment
    def segment(bundle,a,b,group,warmup_done,branch=False):
        index,extra=divmod(b-SPEC['leading'],E)
        assert extra==0 and b-a==E and index>src.P
        stage=phase(cfg,index)
        assert (stage=='decay')==branch
        if stage=='prefix':
            return original(bundle,a,b,group,warmup_done,branch=False)
        for j in range(a,b,240):
            if worker.rt.STOP:raise SystemExit(75)
            end=min(j+240,b)
            lr,wd=rates(stage=='rise',end-a)
            loss=worker.rt.train_step(*bundle,worker.BATCH,j,end,group['lr']*lr,group['wd']*wd)
        return loss
    return segment

def train(arm,c,rt,torch):
    folder=root/arm
    bulk=storage/arm
    for path in (folder,bulk,bulk/'work'):path.mkdir(exist_ok=True)
    if not (folder/'config.json').exists():atomic_json(folder/'config.json',c)
    assert read(folder/'config.json')==c
    if not (folder/'complete.json').exists():
        if not rt.restart_pointer(bulk):
            if arm=='prefix':src.initialize(c,bulk,rt)
            else:
                state=rt.saved_state(storage/'prefix')
                assert state['identity']==pre and state['completed']==start
                assert state['snapshots']==read(root/'prefix/complete.json')['snapshots']
                state.update(identity=c,snapshots=[])
                torch.save(state,bulk/'work/restart_0.pt')
                del state
                atomic_json(bulk/'work/restart.json',dict(slot=0,update=start,row=SPEC['leading']+start*E,snapshots=0))
        engine.train(c,folder,bulk)
    obj=read(folder/'complete.json')
    assert obj['config']==c and rt.restart_pointer(bulk)['update']==c['epochs']
    seq=obj['snapshots']
    assert [s['anchor'] for s in seq]==list(range(c['reuse']+1,c['epochs']+1))
    assert all(phase(c,s['anchor'])==s['role'] for s in seq)
    print('VERIFIED',arm,len(seq))
    return [(bulk,s) for s in seq]

def score(rows,rt,torch):
    import numpy as np
    from cim_fine.cim_select import Fits
    assert [s['anchor'] for _,s in rows]==list(range(1,limit+1))
    stages=[s['role'] for _,s in rows]
    labels=[s['role']+'-'+str(s['anchor']) for _,s in rows]
    x=np.empty((limit,2097152),np.float32)
    for i,(path,s) in enumerate(rows):
        x[i]=rt.read_snapshot(path,'calib',s)
        assert abs(x[i].mean(dtype=np.float64)+s['calib']['nll'])<1e-8
    fit=Fits(x,labels,root/'fits')
    assert fit.backend=='cuda'
    del x
    parts={'all':range(limit),'valleys':range(start,limit,2),'prefix_valleys':[*range(start),*range(start,limit,2)]}
    results={}
    for key,ix in parts.items():
        sol=fit.fit(list(ix))
        assert sol['ids']==[labels[i] for i in ix] and sol['gap']<=1e-7
        w=np.zeros(limit)
        w[list(ix)]=sol['weights']
        assert w.min()>=0 and abs(w.sum()-1)<1e-9
        mass={r:float(w[np.array(stages)==r].sum()) for r in ('prefix','decay','rise')}
        active={r:int(((w>1e-10)&(np.array(stages)==r)).sum()) for r in mass}
        results[key]=dict(ids=labels,weights=w.tolist(),candidates=len(ix),calibration_nll=sol['loss'],
                          gap=sol['gap'],mass=mass,active=active)
        print('CALIB',key,sol['loss'],mass,active)
    del fit
    gc.collect()
    torch.cuda.empty_cache()
    pred={k:torch.zeros(9998336,dtype=torch.float64,device='cuda') for k in parts}
    for i,(path,s) in enumerate(rows):
        if any(r['weights'][i]>0 for r in results.values()):
            v=rt.read_snapshot(path,'val',s)
            assert abs(v.mean(dtype=np.float64)+s['val']['nll'])<1e-8
            p=torch.as_tensor(v,device='cuda',dtype=torch.float64).exp_()
            for k,r in results.items():
                if r['weights'][i]>0:pred[k].add_(p,alpha=r['weights'][i])
    vectors={}
    for k,q in pred.items():
        vec=-q.log().view(4882,2048).mean(1).cpu().numpy()
        assert np.isfinite(vec).all()
        results[k]['validation_nll']=float(vec.mean())
        vectors[k]=vec.tolist()
        print('FINAL',k,len(parts[k]),results[k]['validation_nll'])
    atomic_json(root/'rows.json',vectors)
    atomic_json(root/'result.json',dict(config=cfg,job=os.environ['SLURM_JOB_ID'],fits=results))

def run():
    import torch,worker
    from cycle_grid import runtime as rt
    assert os.environ['SLURM_JOB_ID'] and torch.cuda.is_bf16_supported() and worker.rt is rt
    with (root/'lock').open('a+') as lock,patch.object(engine,'role',phase),patch.object(worker,'segment',segment_fn(worker)):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows=[(src.BULK/'prefix',s) for s in read(src.DEST/'prefix/complete.json')['snapshots']]
        rows+=train('prefix',pre,rt,torch)
        rows+=train('cycles',cfg,rt,torch)
        if not (root/'result.json').exists():
            gc.collect()
            torch.cuda.empty_cache()
            score(rows,rt,torch)
        assert read(root/'result.json')['config']==cfg
        print('DONE',len(rows))

if __name__=='__main__':
    verify()
    if sys.argv[1]=='plan':
        print(root,[(i,phase(cfg,i)) for i in (90,91,92,225,226)],rates(False,240),rates(False,E),rates(True,E))
    elif sys.argv[1]=='train':run()
    else:raise ValueError(sys.argv[1])
