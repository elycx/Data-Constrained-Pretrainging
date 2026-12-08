"""Recoverable exact-data trainer using pinned upstream model and optimizer."""
import argparse
import json
import math
import os
import random
import signal
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from cim_common import BASE,DATA,ROOT,PLAN,U,L,E,atomic_json,digest,schedule,targets_at,run_row

def upstream(d,r):
    source=(ROOT/'upstream/train.py').read_text().split('torch.backends.cuda.matmul.allow_tf32 = True')[0]
    start=source.index('parser = argparse.ArgumentParser')
    stop=source.index('# =============================================================================\n# Hyperparameters')
    args=SimpleNamespace(U=20,d=d,R=r,elr=None,wd=None,device_batch_size={6:40,8:40,11:40,15:24}[d])
    source=source[:start]+source[stop:]
    source=source.replace('_fa3 = _load_fa3()','_fa3 = None  # frozen SDPA backend, as historical pilots')
    ns={'args':args,'__name__':'cim_upstream'}
    exec(compile(source,str(ROOT/'upstream/train.py'),'exec'),ns)
    return ns

class Rows:
    def __init__(self,seed):
        self.tokens=np.memmap(DATA/'train.bin',dtype=np.uint16,mode='r')
        assert len(self.tokens)==U
        self.seed=seed;self.epoch=-1;self.perm=None
    def ids(self,start,count):
        result=[]
        for pos in range(start,start+count):
            epoch,j=divmod(pos,E)
            if epoch!=self.epoch:
                g=torch.Generator().manual_seed(self.seed*1000003+epoch+1)
                self.perm=torch.randperm(E-1,generator=g).numpy();self.epoch=epoch
            result.append(int(self.perm[j]) if j<E-1 else E-1)
        return result
    def get(self,ids):
        x=np.full((len(ids),L),50256,dtype=np.int64);y=np.full_like(x,-100)
        for i,row in enumerate(ids):
            start=row*L;n=min(L,U-start)
            y[i,:n]=self.tokens[start:start+n]
            x[i,0]=int(self.tokens[start-1]) if start else 50256
            if n>1:x[i,1:n]=self.tokens[start:start+n-1]
        return torch.from_numpy(x).pin_memory().cuda(non_blocking=True),torch.from_numpy(y).pin_memory().cuda(non_blocking=True)

@torch.no_grad()
def evaluate(model,split,batch,path):
    tokens=np.memmap(DATA/f'{split}.bin',dtype=np.uint16,mode='r')
    rows=(len(tokens)-1)//L
    temp=path.with_suffix('.tmp')
    output=np.memmap(temp,dtype=np.float32,mode='w+',shape=(rows,L))
    model.eval()
    for start in range(0,rows,batch):
        ids=np.arange(start,min(start+batch,rows));idx=ids[:,None]*L+np.arange(L+1)
        arr=np.asarray(tokens[idx],dtype=np.int64)
        xy=torch.from_numpy(arr).pin_memory().cuda(non_blocking=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            loss=model(xy[:,:-1].contiguous(),xy[:,1:].contiguous(),reduction='none')
        output[start:start+len(ids)]=-loss.float().view(len(ids),L).cpu().numpy()
    output.flush();del output;temp.replace(path);model.train()
    return dict(tokens=rows*L,path=str(path),dtype='float32',sha256=digest(path))

def train(row,folder,soft_seconds=1800):
    d=int(row['depth']);seed=int(row['seed']);q=int(row['sequence_rows']);r=float(row['R'])
    folder.mkdir(parents=True,exist_ok=True)
    source_files=[ROOT/'upstream/train.py',Path(__file__),ROOT/'reproduction/cim_common.py',PLAN/'trajectory_reuse.csv']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in source_files}
    identity=dict(run=row,coverage='pre-cycle replay',code_sha256=hashes,data_manifest=json.loads((DATA.parent/'data_manifest.json').read_text()),
                  attention_backend='SDPA; effective-edge FLOPs primary, dense-mask upper bound reported separately')
    identity_path=folder/'identity.json'
    if identity_path.exists():assert json.loads(identity_path.read_text())==identity,'Config/source mismatch; refuse resume'
    else:atomic_json(identity_path,identity)
    if (folder/'complete.json').exists():print('Preserve completed',row['run_id'],flush=True);return
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    ns=upstream(d,r)
    config=ns['GPTConfig'](n_layer=d,n_head=d,n_embd=64*d)
    with torch.device('meta'):model=ns['GPT'](config)
    model.to_empty(device='cuda');model.init_weights()
    # Upstream rounds HP to 4 significant digits; use the frozen plan's full precision.
    n=int(row['N']);elr=3.953e4*U**-1.0141*n**.2735*r**.1199;wd=107.5*U**-.8702*n**.3978*r**.6600
    optimizer=model.setup_optimizer(elr/wd,wd)
    half,_,batches=schedule(q)
    warmup=max(1,min(200,len(batches)//10))
    batches=[(a,b) for a,b in batches if b<=half]
    validation_rows={b for a,b in batches if targets_at(a)//U<targets_at(b)//U}
    validation_rows.add(half)
    assert batches[-1][1]==half
    batch=ns['device_batch_size'];loader=Rows(seed);completed=0;snapshots=[];spent=0.
    ckpt=folder/'resume.pt'
    if ckpt.exists():
        state=torch.load(ckpt,map_location='cuda',weights_only=False)
        assert state['identity']==identity
        model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        completed=state['completed'];snapshots=state['snapshots'];spent=state['spent']
        torch.set_rng_state(state['torch_rng'].cpu());torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        np.random.set_state(state['np_rng']);random.setstate(state['python_rng'])
        print('RESUME',row['run_id'],completed,flush=True)
    compiled=torch.compile(model,dynamic=True)
    start_time=time.monotonic();last_save=start_time;stop_requested=[False]
    signal.signal(signal.SIGTERM,lambda *_:stop_requested.__setitem__(0,True))
    def checkpoint():
        state=dict(identity=identity,model=model.state_dict(),optimizer=optimizer.state_dict(),completed=completed,
                   snapshots=snapshots,spent=spent+time.monotonic()-start_time,
                   torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                   np_rng=np.random.get_state(),python_rng=random.getstate(),next_row=batches[completed][0] if completed<len(batches) else half)
        # Stateless loader reconstructs permutation from (seed, absolute next_row); no prefetch.
        temp=folder/'resume.new.pt';torch.save(state,temp)
        if ckpt.exists():ckpt.replace(folder/'resume.previous.pt')
        temp.replace(ckpt)
        atomic_json(folder/'progress.json',dict(completed=completed,total=len(batches),rows=batches[completed-1][1] if completed else 0,snapshots=len(snapshots),elapsed=state['spent']))
    print(json.dumps(dict(run=row,prefix_updates=len(batches),warmup=warmup,elr=elr,wd=wd,
                          batch=batch,torch=torch.__version__,gpu=torch.cuda.get_device_name())),flush=True)

    def validate(rows):
        path=folder/f'val_{completed:04d}_logp.f32'
        meta=evaluate(compiled,'val',batch,path)
        logp=np.memmap(path,dtype=np.float32,mode='r')
        nll=float(-logp.mean(dtype=np.float64))
        assert math.isfinite(nll)
        epoch=targets_at(rows)/U
        snapshots.append(dict(update=completed,rows=rows,epoch=epoch,nll=nll,val=meta))
        atomic_json(folder/'snapshots.json',snapshots)
        print(f'VALIDATION update={completed} epoch={epoch:.7f} nll={nll:.8f}',flush=True)

    if completed==0 and not snapshots:
        validate(0)
    for i,(a,b) in enumerate(batches[completed:],completed):
        if i<warmup:lrm=wdm=(i+1)/warmup
        else:lrm=wdm=1.
        for group in optimizer.param_groups:
            group['lr']=group['initial_lr']*lrm;group['weight_decay']=group['initial_wd']*wdm
        ids=loader.ids(a,b-a);valid=sum(min(L,U-j*L) for j in ids);loss_sum=0.
        for at in range(0,len(ids),batch):
            x,y=loader.get(ids[at:at+batch])
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=compiled(x,y,reduction='none').sum()/valid
            loss.backward();loss_sum+=float(loss.detach())
        if not math.isfinite(loss_sum):checkpoint();raise RuntimeError('Nonfinite training loss')
        optimizer.step();model.zero_grad(set_to_none=True);completed=i+1
        if completed%20==0 or completed==len(batches):
            print(f'PROGRESS {row["run_id"]} update={completed}/{len(batches)} rows={b}/{half} R={targets_at(b)/U:.6f} train_nll={loss_sum:.6f} elapsed={spent+time.monotonic()-start_time:.1f}',flush=True)
        if b in validation_rows:
            validate(b)
        if time.monotonic()-last_save>120:checkpoint();last_save=time.monotonic()
        if stop_requested[0] or time.monotonic()-start_time>soft_seconds:
            checkpoint();print('SAFE_STOP; checkpoint committed; needs continuation',flush=True);raise SystemExit(75)
    checkpoint()
    atomic_json(folder/'complete.json',dict(identity=identity,snapshots=snapshots,updates=completed,
                rows=half,training_target_tokens=targets_at(half),R=targets_at(half)/U,
                elapsed_seconds=spent+time.monotonic()-start_time))
    print('COMPLETE',row['run_id'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run-id',required=True)
    a=p.parse_args()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert json.loads((BASE/'gpu_gate.json').read_text())['passed']
    old=json.loads((BASE/'runs'/a.run_id/'complete.json').read_text())['identity']
    row=run_row(a.run_id)
    assert old['run']==row
    for split in ('train','val'):
        meta=old['data_manifest'][split]
        path=DATA/f'{split}.bin'
        assert path.stat().st_size==meta['tokens']*2 and digest(path)==meta['sha256']
    train(row,Path(__file__).resolve().parent/'run')
