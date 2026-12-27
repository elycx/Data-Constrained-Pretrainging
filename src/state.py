"""Train depth-first over the exact-prefix tree for one optimizer pair."""
import csv, gc, io, os, random, socket, sys, time, signal, subprocess
from pathlib import Path
import numpy as np
import torch
import engine as h
from engine import HOME,OUT,rt,read,save,logged,guard,sha,filehash
def tasks(group):
    seq={}
    for c,b in group:
        path=list(h.schedule(c,b['updates']))
        k=c['id']
        assert len(path)==b['updates'] and path[-1][2]==b['rows']
        assert all(x[1]==(0 if i==0 else path[i-1][2]) and x[0]==i+1 and x[5]==(.95 if x[3]<=c['LS'] else .97) for i,x in enumerate(path))
        assert [x[3] for x in path if x[-1]]==list(range(1,b['snapshots']+1))
        assert [x[3]-c['LS'] for x in path if x[-1] and x[4]=='decay']==list(map(int,c['decay_epochs_in_interval'].split()))
        seq[k]=path
    return seq

def checkpoint(bundle):
    model,opt,_,_=bundle
    data=io.BytesIO()
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
              cuda_rng=torch.cuda.get_rng_state_all(),python_rng=random.getstate(),np_rng=np.random.get_state()),data)
    return data


def cache_file(i,slot):
    assert len(i)==16 and slot.startswith('n') and len(slot)==17
    assert all(c in '0123456789abcdef' for c in i+slot[1:])
    return HOME/'recovery'/f'task{i}_{slot}.pt'

def persist(i,slot,bundle,ids,trace,bank,snaps,data=None):
    # One immutable file per shared fork, plus a single rolling leaf checkpoint.
    p=cache_file(i,slot)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.writing')
    content=data if data is not None else checkpoint(bundle)
    view=content.getbuffer()
    meta=dict(ids=ids,step=len(trace),trace=trace,snaps=snaps,
              manifest=filehash(HOME/'manifest.json'),state_sha=h.sha(view),length=len(view))
    with tmp.open('wb') as f:
        f.write(view)
        mark=f.tell()
        with io.BytesIO() as aux:
            torch.save(meta,aux)
            f.write(aux.getbuffer())
        f.write(mark.to_bytes(8,'little'))
        f.flush();os.fsync(f.fileno())
    del view
    tmp.replace(p)
    logged('SAVED RECOVERY',i,slot,len(trace),ids)

def resume(i,slot,ids,bundle,start,end):
    p=cache_file(i,slot)
    if not p.exists():return None
    assert not p.is_symlink()
    with p.open('rb') as f:
        f.seek(-8,2)
        stop=f.tell()
        mark=int.from_bytes(f.read(8),'little')
        assert 0<mark<stop
        f.seek(mark)
        meta=torch.load(io.BytesIO(f.read(stop-mark)),weights_only=False,map_location='cpu')
        assert meta['manifest']==filehash(HOME/'manifest.json') and meta['length']==mark
        if ids!=meta['ids']:
            assert slot=='latest'
            return None
        f.seek(0)
        raw=f.read(mark)
        assert h.sha(raw)==meta['state_sha']
    n=meta['step']
    assert start<n<=end
    meta['bank']=[h.load_prediction(s) for s in meta['snaps']]
    assert len(meta['trace'])==n and len(meta['bank'])==len(meta['snaps'])
    restore(io.BytesIO(raw),bundle,n)
    logged('RESUMED',i,slot,n,ids)
    return meta['trace'],meta['bank'],meta['snaps']

def restore(data,bundle,step):
    model,opt,_,loader=bundle
    data.seek(0)
    state=torch.load(data,map_location='cpu',weights_only=False)
    rt.restore(state,model,opt)
    model.zero_grad(set_to_none=True)
    loader.epoch=-1
    loader.perm=None
    h.confirm_steps(opt,step)
    actual=opt.state_dict()
    assert actual['param_groups']==state['optimizer']['param_groups']
    for k,v in state['model'].items():assert torch.equal(model.state_dict()[k].cpu(),v)
    for k,vals in state['optimizer']['state'].items():
        for name,v in vals.items():
            got=actual['state'][k][name]
            assert torch.equal(got.cpu(),v) if torch.is_tensor(v) else got==v
    assert torch.equal(torch.get_rng_state(),state['torch_rng'])
    assert all(torch.equal(x,y) for x,y in zip(torch.cuda.get_rng_state_all(),state['cuda_rng']))
    logged('RESTORE VERIFIED',step)

def ready(key,b):
    d=OUT/key
    if not (d/'complete.json').exists():
        if not (d/'M1'/'result.json').exists():return False
        v=h.verify_result(d/'M1',b)
        assert len(read(d/'trace.json'))==b['updates'] and v['snapshots']==read(d/'snapshots.json')
        save(d/'complete.json',dict(key=key,job=v['job'],updates=b['updates'],snapshots=b['snapshots'],
            C_actual=b['C_actual'],result_sha256=filehash(d/'M1'/'result.json'),trace_sha256=filehash(d/'trace.json')))
    r=h.verify_result(d/'M1',b)
    assert read(d/'complete.json')['result_sha256']==filehash(d/'M1'/'result.json')
    assert all(x['origin']==key for x in r['snapshots'])
    return True
