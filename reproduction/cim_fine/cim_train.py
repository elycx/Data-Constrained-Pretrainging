"""Recoverable exact-data trainer using pinned upstream model and optimizer."""
import argparse
import copy
import hashlib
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
from cim_common import BASE,DATA,ROOT,PLAN,U,L,E,RUNS,atomic_json,digest,schedule,targets_at,run_row

def upstream(d,r):
    source=(ROOT/'upstream/train.py').read_text().split('torch.backends.cuda.matmul.allow_tf32 = True')[0]
    start=source.index('parser = argparse.ArgumentParser')
    stop=source.index('# =============================================================================\n# Hyperparameters')
    args=SimpleNamespace(U=20,d=d,R=r,elr=None,wd=None,device_batch_size={4:40,5:40,6:40,7:40,8:40}[d])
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

def atomic_torch(path,value):
    temp=path.with_suffix('.tmp');torch.save(value,temp);temp.replace(path)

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

def train(row,folder,soft_seconds=4500,gate=False):
    d=int(row['depth']);seed=int(row['seed']);q=int(row['sequence_rows']);r=float(row['R'])
    folder.mkdir(parents=True,exist_ok=True)
    source_files=[ROOT/'upstream/train.py',Path(__file__),Path(__file__).with_name('cim_common.py'),PLAN/'trajectory_reuse.csv']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in source_files}
    identity=dict(run=row,code_sha256=hashes,data_manifest=json.loads((DATA.parent/'data_manifest.json').read_text()),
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
    half,ends,batches=schedule(q);warmup=max(1,min(200,len(batches)//10))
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
                   np_rng=np.random.get_state(),python_rng=random.getstate(),next_row=batches[completed][0] if completed<len(batches) else q)
        # Stateless loader reconstructs permutation from (seed, absolute next_row); no prefetch.
        temp=folder/'resume.new.pt';torch.save(state,temp)
        if ckpt.exists():ckpt.replace(folder/'resume.previous.pt')
        temp.replace(ckpt)
        atomic_json(folder/'progress.json',dict(completed=completed,total=len(batches),rows=batches[completed-1][1] if completed else 0,snapshots=len(snapshots),elapsed=state['spent']))
    print(json.dumps(dict(run=row,updates=len(batches),warmup=warmup,elr=elr,wd=wd,batch=batch,gpu=torch.cuda.get_device_name())),flush=True)
    for i,(a,b) in enumerate(batches[completed:],completed):
        if i<warmup:lrm=wdm=(i+1)/warmup
        elif b<=half:lrm=wdm=1.
        else:
            cycle_start=half if b<=ends[0] else next(x for x,y in zip(ends,ends[1:]) if x<b<=y)
            cycle_end=next(x for x in ends if b<=x)
            frac=(b-cycle_start)/(cycle_end-cycle_start);lrm=1-.92*frac;wdm=.7+.3*frac
        for group in optimizer.param_groups:
            group['lr']=group['initial_lr']*lrm;group['weight_decay']=group['initial_wd']*wdm
        ids=loader.ids(a,b-a);valid=sum(min(L,U-j*L) for j in ids);loss_sum=0.
        for at in range(0,len(ids),batch):
            x,y=loader.get(ids[at:at+batch])
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=compiled(x,y,reduction='none').sum()/valid
            loss.backward();loss_sum+=float(loss.detach())
        if not math.isfinite(loss_sum):checkpoint();raise RuntimeError('Nonfinite training loss')
        optimizer.step();model.zero_grad(set_to_none=True);completed=i+1
        if completed%20==0 or b in ends or completed==len(batches):
            print(f'PROGRESS {row["run_id"]} update={completed}/{len(batches)} rows={b}/{q} R={targets_at(b)/U:.6f} train_nll={loss_sum:.6f} elapsed={spent+time.monotonic()-start_time:.1f}',flush=True)
        if b in ends:
            tag=f'snapshot_{len(snapshots):03d}';snap=dict(index=len(snapshots),row=b,epoch=targets_at(b)/U,update=completed)
            atomic_torch(folder/f'{tag}.pt',model.state_dict())
            for split in ['calib','val']:snap[split]=evaluate(compiled,split,batch,folder/f'{tag}_{split}_logp.f32')
            snapshots.append(snap);atomic_json(folder/'snapshots.json',snapshots);checkpoint();last_save=time.monotonic()
        if time.monotonic()-last_save>120:checkpoint();last_save=time.monotonic()
        if stop_requested[0] or time.monotonic()-start_time>soft_seconds:
            checkpoint();print('SAFE_STOP; checkpoint committed; needs continuation',flush=True);raise SystemExit(75)
    checkpoint()
    atomic_json(folder/'complete.json',dict(identity=identity,snapshots=snapshots,updates=completed,
                rows=q,training_target_tokens=targets_at(q),R=r,elapsed_seconds=spent+time.monotonic()-start_time))
    print('COMPLETE',row['run_id'],flush=True)

def gate_checks():
    loader=Rows(0)
    x,y=loader.get([0,E-1]);assert int((y!=-100).sum())==L+1280
    summaries=[]
    for d in [4,5,7]:
        row=next(r for r in RUNS if int(r['depth'])==d)
        r=float(row['R']);n=int(row['N']);ns=upstream(d,r)
        torch.manual_seed(17)
        config=ns['GPTConfig'](n_layer=d,n_head=d,n_embd=64*d)
        assert config.mup_base_n_embd==384
        with torch.device('meta'):model=ns['GPT'](config)
        model.to_empty(device='cuda');model.init_weights()
        expected=next(m for m in __import__('cim_common').MODELS if int(m['depth'])==d)
        assert sum(p.numel() for p in model.parameters())==int(expected['N_total'])
        assert abs(model.output_mult-384/(64*d))<1e-14
        elr=3.953e4*U**-1.0141*n**.2735*r**.1199
        wd=107.5*U**-.8702*n**.3978*r**.6600
        opt=model.setup_optimizer(elr/wd,wd)
        for group in opt.param_groups:
            group['lr']*=.1;group['weight_decay']*=.1
        xx,yy=loader.get([0]);xx=xx[:,:64].contiguous();yy=yy[:,:64].contiguous()
        def update():
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(xx,yy)
            loss.backward()
            assert math.isfinite(float(loss.detach())) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            opt.step();model.zero_grad(set_to_none=True)
            return float(loss.detach())
        first=update()
        checkpoint=BASE/f'gate_d{d}.pt'
        atomic_torch(checkpoint,dict(model=model.state_dict(),optimizer=opt.state_dict()))
        expected_loss=update();weights={k:v.clone() for k,v in model.state_dict().items()}
        state=torch.load(checkpoint,map_location='cuda',weights_only=False)
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);actual=update()
        assert abs(expected_loss-actual)<1e-7 and all(torch.equal(weights[k],v) for k,v in model.state_dict().items())
        summaries.append(dict(depth=d,N=n,total_parameters=sum(p.numel() for p in model.parameters()),mup_base_width=384,readout_multiplier=model.output_mult,first_loss=first,restore_loss=actual,disk_optimizer_restore_bitwise=True))
        print('GATE_DEPTH_PASSED',d,flush=True)
        del model,opt,state,weights;torch.cuda.empty_cache()
    atomic_json(BASE/'gpu_gate.json',dict(passed=True,new_depths=summaries,coverage_tail_targets=1280,torch=torch.__version__,gpu=torch.cuda.get_device_name()))
    print('GPU_GATE_PASSED',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-id');p.add_argument('--gate',action='store_true');a=p.parse_args()
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if a.gate:gate_checks()
    else:
        assert json.loads((BASE/'gpu_gate.json').read_text())['passed']
        for split,meta in json.loads((DATA.parent/'data_manifest.json').read_text()).items():
            path=DATA/f'{split}.bin'
            assert path.stat().st_size==meta['tokens']*2 and digest(path)==meta['sha256']
        train(run_row(a.run_id),BASE/'runs'/a.run_id)
