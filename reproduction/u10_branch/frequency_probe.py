"""Short integration probes. Check every optimizer step against the full schedule."""
import os,sys,math,time,gc,shutil,tempfile
from pathlib import Path
from unittest.mock import patch
from frequency import OUT,engine,config,role,read,atomic_json,basepath,verify,digest,schedule
TEST=OUT/'probes'
def plan(v):
    c=config(*v)
    verify(c)
    p=read(basepath(c['depth']))
    k=55 if c['depth']==9 else 45
    assert c['depth'] in (9,10) and c['epochs']>k and c['reuse']==0
    assert any(role(c,i)=='decay' for i in range(1,k+1))
    return dict(c,epochs=k,flops=(p['leading']+k*4883)*p['arch']['row_flops'],
        full_epochs=c['epochs'],full_flops=c['flops'],probe=digest(Path(__file__)))
def test(c):
    import torch,worker
    from cycle_grid import runtime as rt
    folder=TEST/c['key']
    folder.mkdir(parents=True,exist_ok=True)
    assert not (folder/'result.json').exists() and os.environ['SLURM_JOB_ID']
    assert torch.cuda.is_bf16_supported()
    orig=rt.train_step
    traces=[]
    a0=c['leading']
    def debug(model,optimizer,compiled,loader,batch,a,b,lr,wd):
        i=0 if a<a0 else (a-a0)//4883+1
        decay=role(c,i)=='decay'
        assert a==0 if not traces else a==traces[-1]['end']
        assert b>a and b-a<=240
        if decay:
            t=(b-a0-(i-1)*4883-240)/(4883-240)
            want=(1-.92*t,.70+.30*t)
        else:
            ramp=min(1.,(1+len(traces))/200)
            want=(ramp,.85*ramp)
        assert abs(lr/c['lr']-want[0])<1e-10 and abs(wd/c['wd']-want[1])<1e-10
        loss=orig(model,optimizer,compiled,loader,batch,a,b,lr,wd)
        assert math.isfinite(loss)
        traces.append(dict(step=len(traces)+1,anchor=i,role=role(c,i),begin=a,end=b,lr=lr,wd=wd,loss=loss))
        return loss
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='freq_test_') as temp,patch.object(rt,'train_step',debug),patch.object(engine,'role',role):
        path=Path(temp)
        engine.train(c,folder,path)
        assert len(traces)==math.ceil(a0/240)+21*c['epochs']
        assert traces[-1]['end']==a0+c['epochs']*4883
        atomic_json(folder/'trace.json',traces)
        snaps=read(folder/'complete.json')['snapshots']
        assert [(s['anchor'],s['role']) for s in snaps]==[(i,role(c,i)) for i in range(1,c['epochs']+1)]
        gc.collect()
        torch.cuda.empty_cache()
        engine.score(c,folder,path,snaps)
        r=read(folder/'result.json')
        assert r['gap']<=1e-7 and abs(sum(read(folder/'rows.json'))/4882-r['validation_nll'])<1e-9
        print('PROBE_VERIFIED',c['key'],len(traces),c['flops'],r['calibration_nll'])
if __name__=='__main__':
    if sys.argv[1]=='plan':
        TEST.mkdir(exist_ok=True)
        for d in (9,10):
            for y in range(3):plan((y,d,140,60,0))
    else:test(plan(tuple(map(int,sys.argv[1:]))))
