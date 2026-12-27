"""Shared scoring, data and training state for LS10."""
import fcntl, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
import training_recipe as recipe
import runtime as rt
import cim_select
from runtime import ROOT, digest
from campaign import HOME, OUT, U, SEED
from inputs import verify, data_dir

SPLITS = TRAIN = data_dir(U)
SIZES={'calib':2097152,'val':9998336}
L=recipe.L
E=recipe.stride(U)*recipe.BATCH
W=recipe.WARM
recipe.configure_runtime(rt, TRAIN, U)

def read(p):return json.loads(p.read_text())
def put(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp-'+str(os.getpid()))
    with t.open('wb') as f:
        f.write(b);f.flush();os.fsync(f.fileno())
    t.replace(p)
def save(p,v):put(p,(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1)+'\n').encode())
def sha(x):return hashlib.sha256(x).hexdigest()
def filehash(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def logged(*args):print(time.strftime('%FT%T%z'),*args,flush=True)
def guard(p,obj):
    if not p.exists():save(p,obj)
    assert read(p)==obj,p
def lock(p):
    f=p.open('a')
    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return f
def schedule(c,limit):
    return recipe.schedule(c,limit,U)

def valrows(logp,w):
    """Stable log(sum_i w_i p_i) in double precision, batched over token positions."""
    n=logp[0].size
    all_log=np.empty(n,dtype=np.float64)
    for a in range(0,n,65536):
        p=np.stack([x[a:a+65536] for x in logp]).astype(np.float64)
        s=p.max(axis=0)
        p-=s;np.exp(p,out=p)
        all_log[a:a+len(s)]=np.log(w@p)+s
    assert np.isfinite(all_log).all()
    return all_log


def fit_pool(path,bank,snaps):
    ids=[str(s['step'])+'-'+s['calib']['sha256'] for s in snaps]
    assert len(set(ids))==len(ids)==len(bank)
    # Each prefix is its own short selection invocation, independent of training elapsed time.
    cim_select.JOB_START=time.monotonic()
    fit=cim_select.Fits(np.stack([v['calib'] for v in bank]),ids,path/'fits')
    ans=fit.fit(list(range(len(ids))))
    assert ans['ids']==ids and ans['gap']<=1e-7
    w=np.array(ans['weights'],dtype=np.float64)
    assert w.min()>=0 and abs(w.sum()-1)<1e-9
    return w,ans

def score(path,budget,bank,snaps):
    assert len(bank)==len(snaps)==budget['snapshots']
    assert snaps[-1]['flops']==budget['last_snapshot_C'] and all(s['step']<=budget['updates'] for s in snaps)
    assert all(s['role'] in ('initial','stable','decay') for s in snaps)
    assert all(s.get('epoch',i)==i for i,s in enumerate(snaps,1))
    assert all(sha(rec[k])==s[k]['sha256'] for rec,s in zip(bank,snaps) for k in SIZES)
    path.mkdir(parents=True,exist_ok=True)
    if (path/'result.json').exists():
        prior=verify_result(path,budget)
        assert prior['snapshots']==snaps
        return prior
    w,fit=fit_pool(path,bank,snaps)
    out=dict(budget=budget,job=os.environ.get('SLURM_JOB_ID', f'local-{os.getpid()}'),snapshots=snaps,
             weights=w.tolist(),gap=fit['gap'],solver=fit['solver'],active=int((w>1e-10).sum()),
             ess=float(1/(w@w)),files={})
    for split in SIZES:
        mixture=valrows([v[split] for v in bank],w)
        rows=-mixture.reshape(-1,L).mean(1)
        out[split+'_nll']=float(rows.mean())
        if split=='calib':assert abs(out['calib_nll']-fit['loss'])<1e-8
        else:
            out['dev_nll']=float(rows[:len(rows)//2].mean())
            out['test_nll']=float(rows[len(rows)//2:].mean())
        name=split+'_rows.json'
        save(path/name,rows.tolist())
        out['files'][name]=filehash(path/name)
        from store54 import store_tokens
        out.setdefault("tokens",{})[split]=store_tokens(HOME,budget["id"],split,mixture)
    v=np.array([s['val']['nll'] for s in snaps])
    out.update(mean_individual=float(v.mean()),best_individual=float(v.min()),
               calibration_selected_individual=float(v[np.argmin([s['calib']['nll'] for s in snaps])]),
               weighted_individual=float(w@v),weighted_gain=float(w@v-out['val_nll']),
               mean_gain=float(v.mean()-out['val_nll']))
    save(path/'result.json',out)
    return verify_result(path,budget)

def verify_result(path,budget):
    r=read(path/'result.json')
    assert r['budget']==budget and len(r['weights'])==len(r['snapshots'])==budget['snapshots']
    assert r['gap']<=1e-7 and min(r['weights'])>=0 and abs(sum(r['weights'])-1)<1e-9
    for k,d in r['files'].items():assert filehash(path/k)==d
    for k in SIZES:
        rr=read(path/(k+'_rows.json'))
        assert len(rr)*L==SIZES[k] and abs(np.mean(rr)-r[k+'_nll'])<1e-10
    return r

def confirm_steps(opt,step):
    assert {s['step'] for s in opt.state.values() if 'step' in s}=={step}
    assert sum('second_momentum_buffer' in s for s in opt.state.values())==sum(g['kind']=='muon' for g in opt.param_groups)

def prepare_arrays(loader):
    z=torch.as_tensor(loader.tokens.astype(np.int64),device='cuda')
    x=z[:-1].view(E,L)
    y=z[1:].view(E,L)
    def get(ids):
        idx=torch.tensor(ids,device='cuda')
        return x[idx],y[idx]
    sample=[0,1,E//2,E-1]
    assert all(torch.equal(a,b) for a,b in zip(loader.get(sample),get(sample)))
    loader.get=get
    splits={}
    for k,n in SIZES.items():
        data=torch.as_tensor(np.fromfile(SPLITS/(k+'.bin'),dtype=np.uint16).astype(np.int64),device='cuda')
        splits[k]=(data[:n].view(-1,L),data[1:n+1].view(-1,L))
    return splits

@torch.no_grad()
def evaluate(bundle,arrays):
    model,_,compiled,_=bundle
    model.eval()
    micro = 24 if U==40_000_000 else 30
    rec={}
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]),torch.autocast('cuda',dtype=torch.bfloat16):
            for k,(x,y) in arrays.items():
                out=[-compiled(x[j:j+micro],y[j:j+micro],reduction='none').float().flatten() for j in range(0,len(x),micro)]
                rec[k]=torch.cat(out).cpu().numpy()
                assert rec[k].size==SIZES[k] and np.isfinite(rec[k]).all()
    finally:model.train()
    return rec
