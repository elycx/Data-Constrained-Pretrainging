"""Recreate the original untrained seed-zero D9 and evaluate validation once."""
import sys,os,hashlib
from period_starts import BASE,DEST,SPEC,engine,atomic_json,check,digest

def evaluate():
    import numpy as np
    import torch,worker
    from cycle_grid import runtime as rt
    assert os.environ['SLURM_JOB_ID']
    rt.check_sources(SPEC)
    worker.configure_data()
    c=BASE
    spec=dict(seed=c['seed'],depth=c['depth'],N=c['N'],wd=SPEC['base_wd'],
              lr_multiplier=SPEC['base_lr_multiplier'],transfer_epochs=SPEC['transfer_epochs'])
    model,opt,compiled,loader=rt.build(spec,SPEC['batch'])
    raw=np.memmap(engine.DATA/'val.bin',dtype=np.uint16,mode='r')
    u=torch.as_tensor(raw.astype(np.int64),device='cuda')
    count=(len(raw)-1)//2048*2048
    assert count==9998336 and not opt.state
    a,b=u[:count].view(-1,2048),u[1:count+1].view(-1,2048)
    model.eval()
    print('EVALUATE',spec,torch.__version__,torch.cuda.get_device_name(),flush=True)
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
        loss=torch.cat([compiled(a[i:i+30],b[i:i+30],reduction='none').float().flatten()
                        for i in range(0,len(a),30)]).cpu().numpy()
    assert len(loss)==count and np.isfinite(loss).all() and not opt.state
    result=dict(epoch=0,source='recreated initialization, no optimizer updates',spec=spec,
                nll=float(loss.mean(dtype=np.float64)),tokens=count,job=os.environ['SLURM_JOB_ID'],
                torch=torch.__version__,device=torch.cuda.get_device_name(),sha256=hashlib.sha256(loss).hexdigest())
    atomic_json(DEST/'initial_validation.json',result)
    print('VERIFIED',result)
if __name__=='__main__':
    check()
    assert digest(engine.DATA/'val.bin')==SPEC['data']['val']['sha256']
    if sys.argv[1]=='plan':print('seed',BASE['seed'],'batch',SPEC['batch'],engine.DATA)
    elif sys.argv[1]=='eval' and not (DEST/'initial_validation.json').exists():evaluate()
