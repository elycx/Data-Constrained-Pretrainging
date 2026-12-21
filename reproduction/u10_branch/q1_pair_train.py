"""q1_joint.train with restart states and verification of any reused validation frame."""
import hashlib
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from q1_joint import read, data, basepath, role, atomic_json


def train(c,folder,bulk,prior,checkpoint_every=10,*,initial_weights=None):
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
    elif initial_weights is not None:
        # Start a new schedule from weights only. A restart within that schedule
        # takes precedence and restores the new optimizer's own moments above.
        from q1_joint import digest
        assert digest(initial_weights)==c['initial_sha256']
        weights=torch.load(initial_weights,map_location='cpu',weights_only=True)
        model.load_state_dict(weights,strict=True)
        assert all(torch.equal(v.cpu(),weights[k]) for k,v in model.state_dict().items())
        del weights
        assert not opt.state and c['skipped_updates']==200 and c['stages'][0]=='stable'
        boundary=dict(weights=c['initial_sha256'],optimizer_states=len(opt.state),
                      data_seed=loader.seed,row=c['row_offset'],job=os.environ['SLURM_JOB_ID'])
        atomic_json(folder/'boundary.json',boundary)
        print('WEIGHTS ONLY',boundary)
    rt.trim_pack(bulk,snaps)
    earlier=[]
    if prior and (prior/'progress.json').is_file():
        earlier_pack=Path(read(prior/'location.json')['path'])
        meta=read(prior/'progress.json')
        assert meta['config']==c
        if rt.pack_path(earlier_pack,'val').is_file():
            earlier=meta['snapshots']
    print('PREVIOUS VALIDATION CANDIDATES',len(earlier))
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
        if initial_weights is not None:
            a+=c['row_offset']
            b+=c['row_offset']
            steps+=c['skipped_updates']
        # 'branch' selects the one-epoch cooling schedule in segment. No state restoration.
        loss=worker.segment(bundle,a,b,group,steps,branch=stage=='decay')
        if not i and initial_weights is not None:
            assert all(g['lr']==g['initial_lr']*group['lr'] for g in opt.param_groups)
            assert {s['step'] for s in opt.state.values() if 'step' in s}=={math.ceil((b-a)/240)}
            print('VERIFIED no warmup',a,b,steps,group,loss)
        if i:
            row=dict(anchor=i,role=stage,train_nll=loss,job=os.environ['SLURM_JOB_ID'])
            row['calib']=evaluate('calib')
            # Only reuse a validation frame for the same seed, epoch, training loss
            # and bit-identical 2,097,152 calibration log-probabilities.
            if i<=len(earlier):
                prev=earlier[i-1]
                if (prev['anchor']==i and prev['role']==stage and prev['train_nll']==loss
                        and prev['calib']['sha256']==row['calib']['sha256']):
                    try:
                        info=prev['val']
                        with rt.pack_path(earlier_pack,'val').open('rb') as f:
                            f.seek(info['offset'])
                            frame=f.read(info['bytes'])
                        assert len(frame)==info['bytes']
                        with rt.pack_path(bulk,'val').open('ab') as f:
                            row['val']=dict(info,offset=f.tell())
                            f.write(frame)
                        rt.read_snapshot(bulk,'val',row)  # checks SHA-256
                        row['reused_validation_from']=prev['job']
                    except (OSError,AssertionError,subprocess.CalledProcessError):
                        rt.trim_pack(bulk,snaps+[dict(row,val=snaps[-1]['val'] if snaps else dict(bytes=0,offset=0))])
                        row.pop('val',None)
                        earlier=[]
                else:
                    print('DIVERGED, recomputing validation from epoch',i)
                    earlier=[]
            if 'val' not in row:
                row['val']=evaluate('val')
            snaps.append(row)
            print('EPOCH',i,c['epochs'],stage,row['calib']['nll'],round(time.time()))
        if i and (i%checkpoint_every==0 or i==c['epochs'] or rt.STOP):
            rt.save_state(bulk,model,opt,c,i,b,snaps)
            atomic_json(folder/'progress.json',dict(config=c,snapshots=snaps))
    atomic_json(folder/'complete.json',dict(config=c,snapshots=snaps))
