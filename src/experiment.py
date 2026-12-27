"""Paper U20 D13 R110 M1. Epochs and cycles are both 1-indexed."""
import csv, hashlib, json, math, os, runpy, sys, time, types
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
import training_recipe as tr
from inputs import data_dir, checked_sources, verify as verify_data
OUT=Path(os.environ.get('LS_RUNS',ROOT/'runs')).resolve()/'windows_u20_s0'
DATA=data_dir(20_000_000)
BASE=OUT/'base'
CODE=Path(__file__).resolve().parent
UP=ROOT/'upstream'
CLI=['-U','20','-d','13','-R','110']
PCTS=['10','20','30','40']
K=55
W=5
NPOOL=2*K-W
def read(f): return json.loads(f.read_text())
def write(f,obj):
    t=f.with_suffix(f.suffix+'.partial')
    t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    os.replace(t,f)
def sha(f): return file_sha(f)
def file_sha(f):
    with f.open('rb') as h: return hashlib.file_digest(h,'sha256').hexdigest()
def verify():
    files=checked_sources()
    hashes=verify_data(20_000_000)
    manifest=OUT/'manifest.json'
    content=dict(files=files,data=hashes,seed=0,U=20_000_000)
    if not manifest.exists(): write(manifest,content)
    if read(manifest)!=content: raise RuntimeError('Window environment differs from manifest')

def paper():
    path=UP/'train.py'
    src=path.read_text().split('val_data = TokenRows(')[0]
    assert src.count('_fa3 = _load_fa3()')==1
    src=src.replace('_fa3 = _load_fa3()','_fa3 = None')
    assert src.count('dtype=torch.float16)')==1 and src.count('.half().cpu()')==1
    src=src.replace('dtype=torch.float16)','dtype=torch.float32)').replace('.half().cpu()','.float().cpu()')
    m=types.ModuleType('u20_paper')
    sys.modules[m.__name__]=m
    m.__file__=str(path)
    with patch.object(sys,'argv',[str(path),*CLI,'--data-dir',str(DATA)]):
        exec(compile(src,str(path),'exec'),m.__dict__)
    assert (m.N,m.steps_per_epoch,m.total_steps,m.warmup_steps,m.num_snapshots,m.MUON_MOMENTUM)==(149839872,40,4400,200,K,.95)
    return m
def choose(weights):
    assert len(weights)==NPOOL and min(weights)>=0 and abs(math.fsum(weights)-1)<1e-9
    weights=weights[-K:]
    windows={}
    for pct in PCTS:
        length=(K*int(pct)+50)//100
        sums=[math.fsum(weights[i:i+length]) for i in range(K-length+1)]
        i=next(j for j,v in enumerate(sums) if v<=min(sums)+1e-12)
        windows[pct]=dict(length=length,first_cycle=i+1,last_cycle=i+length,
            first_epoch=K+i+1,last_epoch=K+i+length,mass=sums[i],all_masses=sums)
    return windows
def window(mode):
    if mode=='base': return None
    w=read(BASE/'results.json')['weights']
    win=read(BASE/'windows.json')[mode]
    assert win==choose(w)[mode]
    return win
def replacement(win,e):
    return bool(win and win['first_epoch']<=e<=win['last_epoch'])
def schedule(m,win,step):
    if step<=tr.WARMUP: return tr.warmup_rates(step)
    e,j=divmod(step-1,m.steps_per_epoch)
    role='initial' if e<K else 'stable' if replacement(win,e+1) else 'decay'
    return tr.epoch_step_rates(role,j+1,m.steps_per_epoch)

def fit(folder,info,win):
    import cim_select
    n=info['num_snapshots']
    assert n==NPOOL
    def load(s):
        mat=np.memmap(folder/f'{s}_nll.f32',mode='r',dtype=np.float32).reshape(n,info[s+'_tokens'])
        assert np.isfinite(mat).all()
        return mat
    cal=load('calib')
    digest=sha(folder/'calib_nll.f32')
    cim_select.JOB_START=time.monotonic()
    solver=cim_select.Fits(-cal.astype(np.float32),list(range(W+1,2*K+1)),folder/'fits'/digest)
    sol=solver.fit(list(range(n)))
    cyc=solver.fit(list(range(n-K,n)))
    wc=np.asarray(cyc['weights'])
    del solver
    w=np.array(sol['weights'])
    assert sol['gap']<=1e-7
    if win is None: write(folder/'windows.json',choose(sol['weights']))
    val=load('val')
    mix=np.zeros(val.shape[1])
    for a,row in zip(w,val):
        mix+=a*np.exp(-row.astype(np.float64))
    loss=float(-np.log(mix).mean())
    mix.fill(0.)
    for a,row in zip(wc,val[-K:]):
        mix+=a*np.exp(-row.astype(np.float64))
    cycle_loss=float(-np.log(mix).mean())
    assert math.isfinite(cycle_loss)
    refdir=folder/'paper55'
    refdir.mkdir(exist_ok=True)
    write(refdir/'args.json',dict(info,num_snapshots=K,snapshots=info.get('snapshots',[])[-K:]))
    for name,mat in [('val',val),('calib',cal)]:
        with (refdir/f'{name}_nll.f16').open('wb') as fp:
            for v in mat[-K:]: v.astype(np.float16).tofile(fp)
    assert math.isfinite(loss)
    with (folder/'runs.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['U','d','R','seed','eLR','WD','path'])
        writer.writerow([20,13,110,0,info['elr'],info['wd'],str(refdir)])
    path=UP/'score.py'
    with patch.object(sys,'argv',[str(path),*CLI,'-M','1','--runs-csv',str(folder/'runs.csv'),'--scores-csv',str(folder/'scores.csv')]):
        ref=runpy.run_path(str(path),run_name='__main__')
    pw=np.zeros(n)
    assert ref['n']==K
    pw[n-K+ref['rows']]=ref['w']/ref['w'].sum()
    assert abs(pw.sum()-1)<1e-8
    vs=val.mean(axis=1,dtype=np.float64)
    with (folder/'weights.csv').open('w') as f:
        wr=csv.writer(f)
        wr.writerow(['cycle','epoch','phase','weight','weight55','paper_weight','val_nll','calib_nll'])
        for i in range(n):
            e=W+i+1
            wr.writerow([e-K if e>K else '',e,'initial' if e<=K else 'stable' if replacement(win,e) else 'decay',w[i],wc[e-K-1] if e>K else 0.,pw[i],vs[i],cal[i].mean(dtype=np.float64)])
    stats=dict(calib_nll=sol['loss'],val_nll=loss,gap=sol['gap'],ess=float(1/(w@w)),active=int(sum(w>1e-7)),
        cycle_val=cycle_loss,cycle_calib=cyc['loss'],cycle_gap=cyc['gap'],cycle_weights=wc.tolist(),initial_mass=float(w[:-K].sum()),peak_epoch=int(W+1+w.argmax()),peak_weight=float(w.max()),quintiles=w[-K:].reshape(5,11).sum(axis=1).tolist(),
        mean_single=float(vs.mean()),best_single=float(vs.min()),last_single=float(vs[-1]),
        paper_strategy=ref['strategy'],paper_val=float(ref['loss']),paper_calib=float(ref['calib_loss']),
        calib_sha=digest,val_sha=sha(folder/'val_nll.f32'))
    if win:
        stats.update(delta=loss-read(BASE/'results.json')['val_nll'],
            new_mass=float(w[win['first_epoch']-W-1:win['last_epoch']-W].sum()))
    print(stats,flush=True)
    write(folder/'results.json',dict(**stats,weights=w.tolist(),paper_weights=pw.tolist(),window=win))

def train(task):
    import torch
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    print(torch.cuda.get_device_properties(0))
    verify()
    m=paper()
    mode='base' if task=='prefix' else task
    folder=OUT/mode
    win=window(mode)
    stop=K if task=='prefix' else 2*K
    if (folder/'results.json').exists():
        print('Already scored',mode)
        return
    sets={s:m.TokenRows(DATA/(s+'.bin')) for s in ('val','calib')}
    sizes={s:d.num_rows*m.SEQ_LEN for s,d in sets.items()}
    recipe=dict(U=20,d=13,N=m.N,R=110,seed=0,M=1,elr=m.elr,wd=m.wd,lr_mult=m.lr_mult,
        U_eff=m.U_eff,total_steps=m.total_steps,steps_per_epoch=m.steps_per_epoch,
        warmup_steps=m.warmup_steps,num_snapshots=NPOOL,device_batch_size=m.device_batch_size,
        grad_accum_steps=m.grad_accum_steps,val_tokens=sizes['val'],calib_tokens=sizes['calib'],
        nominal_flops=tr.cost(m.N,m.U,m.total_steps),geometry=tr.metadata(m.N,m.U),
        driver=sha(Path(__file__)),recipe_sha=sha(CODE/'training_recipe.py'),score_sha=sha(UP/'score.py'),
        precision='fp32',selection='105-calibration-weights-last55',upstream=sha(UP/'train.py'),attention='SDPA')
    assert tr.parameters(13)==m.N and tr.stride(m.U)==40 and tr.WARMUP==m.warmup_steps
    assert recipe['nominal_flops']==6*m.N*m.U*110
    print('recipe',recipe,'window',win)
    torch.manual_seed(0)
    with torch.device('meta'):
        model=m.GPT(m.GPTConfig(n_layer=13,n_head=13,n_embd=832))
    model.to_empty(device='cuda')
    model.init_weights()
    assert abs(model.num_params()/m.N-1)<1e-3
    opt=model.setup_optimizer(m.lr_mult,m.wd)
    loader=tr.FullBatchRows(0,data=DATA,u=m.U)
    assert loader.rows==tr.BATCH*m.steps_per_epoch and len(loader.tokens)==m.U_eff+1
    # Full-state checkpoints are at epoch ends, before consuming the next permutation.
    sources=[(folder,stop)]
    if win: sources.append((BASE,win['first_epoch']-1))
    candidates=[(int(f.stem[2:]),f) for home,lim in sources for f in home.glob('ep[0-9][0-9][0-9].pt') if int(f.stem[2:])<=lim and f.stat().st_size]
    start=0
    history=[]
    if candidates:
        start,cpf=max(candidates,key=lambda x:x[0])
        print('restore',cpf,start)
        saved=torch.load(cpf,map_location='cpu',weights_only=False)
        assert saved['recipe']==recipe and saved['epoch']==start
        assert saved['window']==(None if cpf.parent==BASE else win)
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        restored=opt.state_dict()
        assert restored['param_groups']==saved['optimizer']['param_groups']
        for idx,state in saved['optimizer']['state'].items():
            for k,v in state.items():
                a=restored['state'][idx][k]
                if torch.is_tensor(v): assert v.dtype==a.dtype and torch.equal(v,a.cpu())
                else: assert v==a
        torch.set_rng_state(saved['rng'])
        torch.cuda.set_rng_state_all(saved['cuda'])
        history=saved['history']
        assert len(history)==start
        del saved,restored
        if cpf.parent!=folder:
            write(folder/'fork.json',dict(epoch=start,checkpoint=str(cpf),window=win))
    elif task!='prefix': raise RuntimeError('Required parent checkpoint not found')
    if task!='prefix': assert start>=K
    for split,size in sizes.items():
        target=folder/f'{split}_nll.f32'
        src=cpf.parent/target.name if start else target
        nbytes=max(0,start-W)*size*4
        if nbytes:
            assert src.stat().st_size>=nbytes
            if src!=target:
                with src.open('rb') as fp: target.write_bytes(fp.read(nbytes))
        if target.exists():
            with target.open('r+b') as fp: fp.truncate(nbytes)
        if nbytes:
            with target.open('rb') as fp:
                for row in history[W:]:
                    assert hashlib.sha256(fp.read(4*size)).hexdigest()==row[split+'_sha']
    raw=torch.as_tensor(loader.tokens.astype(np.int64),device='cuda')
    xx=raw[:-1].view(loader.rows,tr.L)
    yy=raw[1:].view(loader.rows,tr.L)
    compiled=torch.compile(model,dynamic=False)
    t0=time.monotonic()
    fixed={55,62,69,76,83,90,97,104,110}
    def save(e):
        path=folder/f'ep{e:03d}.pt'
        tmp=folder/'writing.pt.partial'
        torch.save(dict(epoch=e,recipe=recipe,window=win,history=history,model=model.state_dict(),
            optimizer=opt.state_dict(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),tmp)
        os.replace(tmp,path)
        print('saved',path,path.stat().st_size)
        # Retire only this run's temporary recovery slots once their successor exists.
        for old in folder.glob('ep[0-9][0-9][0-9].pt'):
            prev=int(old.stem[2:])
            if prev<e and (mode!='base' or prev not in fixed):
                assert old.parent==folder and not old.is_symlink()
                with old.open('r+b') as f: f.truncate(0)
                old.unlink()
    for e in range(start+1,stop+1):
        for step in range((e-1)*40+1,e*40+1):
            lr,wd=schedule(m,win,step)
            for g in opt.param_groups:
                g['lr']=g['initial_lr']*lr
                g['weight_decay']=g['initial_wd']*wd
            train_loss=torch.zeros((),device='cuda')
            ids=loader.ids((step-1)*tr.BATCH,tr.BATCH)
            ix=torch.tensor(ids,device='cuda')
            bx,by=xx[ix],yy[ix]
            if step==start*40+1:
                assert all(torch.equal(a,b) for a,b in zip((bx,by),loader.get(ids)))
            for j in range(0,tr.BATCH,m.device_batch_size):
                x,y=bx[j:j+m.device_batch_size],by[j:j+m.device_batch_size]
                with m.autocast_ctx: loss=compiled(x,y)
                (loss/m.grad_accum_steps).backward()
                train_loss+=loss.detach()/m.grad_accum_steps
            opt.step()
            model.zero_grad(set_to_none=True)
            if step==(start*40+1) or step%20==0:
                value=train_loss.item()
                assert math.isfinite(value)
                print('step',step,'epoch',e,'loss',value,'lr_wd',lr,wd,'seconds',round(time.monotonic()-t0,2))
        assert loader.epoch==e-1
        row=dict(epoch=e,step=step,loss=value,phase='warmup' if e<=5 else 'stable' if e<=K or replacement(win,e) else 'decay')
        if e>W:
            for split,d in sets.items():
                a=m.per_token_nll(compiled,d).numpy()
                assert a.size==sizes[split] and np.isfinite(a).all()
                row[split+'_loss']=float(a.mean(dtype=np.float64))
                row[split+'_sha']=hashlib.sha256(a.tobytes()).hexdigest()
                path=folder/f'{split}_nll.f32'
                with path.open('ab') as fp:
                    assert fp.tell()==(e-W-1)*a.nbytes
                    fp.write(a.tobytes())
            print('snapshot',e-W,row['phase'],row['val_loss'],row['calib_loss'])
        history.append(row)
        if e==stop or (e<=K and e%8==0) or (e>K and e in fixed): save(e)
    write(folder/(task+'.json'),dict(recipe=recipe,window=win,history=history))
    if task=='prefix': return
    assert len(history)==110 and sum(r['phase']=='stable' for r in history[K:])==(win['length'] if win else 0)
    info=dict(**recipe,snapshots=history[W:])
    write(folder/'args.json',info)
    del compiled,model,opt
    torch.cuda.empty_cache()
    fit(folder,info,win)

def test():
    verify()
    m=paper()
    print('law',m.elr,m.wd,m.lr_mult,m.U_eff,m.N,m.total_steps)
    assert m.get_lr_wd_multipliers(2200)==(1.,1.)
    assert np.allclose(m.get_lr_wd_multipliers(2201),(.977,.7075))
    assert np.allclose(m.get_lr_wd_multipliers(4400),(.08,1.))
    for s in range(1,4401):
        assert schedule(m,None,s)==m.get_lr_wd_multipliers(s)
    assert tr.cost(m.N,m.U,4400)==1977886310400000000
    import torch
    data=tr.FullBatchRows(0,data=DATA,u=m.U)
    assert data.rows==9600 and len(data.tokens)==19660801
    for e in [0,1,54,55,62,109]:
        ids=sum((data.ids(e*data.rows+j*240,240) for j in range(40)),[])
        assert ids==torch.randperm(9600,generator=torch.Generator().manual_seed(e+1)).tolist()
    for w in (np.ones(K),np.arange(K),np.arange(K)[::-1],np.random.default_rng(2).random(K)):
        w=w/w.sum()
        for (pct,win),n in zip(choose([.01]*50+list(w*.5)).items(),(6,11,17,22)):
            expected=np.convolve(w*.5,np.ones(n),'valid')
            assert win['length']==n and np.allclose(win['all_masses'],expected)
            assert win['first_cycle']==np.flatnonzero(expected<=expected.min()+1e-12)[0]+1
            changed=[s for s in range(1,4401) if schedule(m,win,s)!=schedule(m,None,s)]
            assert changed==list(range((win['first_epoch']-1)*40+1,win['last_epoch']*40+1))
    loader=m.DataLoader(DATA/'train.bin',m.device_batch_size,m.U_eff+m.SEQ_LEN,0,device='cpu')
    assert loader.steps_per_epoch==320
    folder=OUT/('test_'+str(time.time_ns()))
    folder.mkdir(exist_ok=True)
    info=dict(num_snapshots=NPOOL,calib_tokens=4096,val_tokens=8192,elr=m.elr,wd=m.wd)
    write(folder/'args.json',info)
    rng=np.random.default_rng(51)
    for split in ('val','calib'):
        rng.uniform(.5,6,(NPOOL,info[split+'_tokens'])).astype(np.float32).tofile(folder/f'{split}_nll.f32')
    fit(folder,info,None)
    assert read(folder/'windows.json')==choose(read(folder/'results.json')['weights'])
    r=read(folder/'results.json')
    assert len(r['weights'])==105 and len(r['cycle_weights'])==55 and r['cycle_gap']<=1e-7
    print('TEST PASS: data, recipe, all 4400 steps, boundaries, ties, both scorers and window manifest')
if __name__=='__main__':
    import fcntl
    if not __debug__: raise RuntimeError('Checks disabled')
    task=sys.argv[1]
    if task!='test' and '--assigned' not in sys.argv:
        raise SystemExit('Require exclusive assignment before training')
    OUT.mkdir(exist_ok=True,parents=True)
    for name in ['base']+PCTS: (OUT/name).mkdir(exist_ok=True)
    if task=='test':
        os.environ.update(CUDA_VISIBLE_DEVICES='',CIM_WEIGHT_DEVICE='cpu')
    elif task not in ['prefix','base']+PCTS:
        raise SystemExit('Unknown task')
    else:
        os.environ['CIM_WEIGHT_DEVICE']='cuda'
    lock=(OUT/(('base' if task=='prefix' else task)+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if task=='test':
        test()
        (OUT/'preflight.ok').write_text(sha(OUT/'manifest.json'))

    else:
        if task=='prefix' and (BASE/'base.json').exists():
            raise SystemExit('Baseline already completed')
        if task=='base' and not (BASE/'prefix.json').exists():
            raise SystemExit('Run prefix first')
        if task in PCTS and not (BASE/'results.json').exists():
            raise SystemExit('Run base first')
        if not (OUT/'preflight.ok').exists() or (OUT/'preflight.ok').read_text()!=sha(OUT/'manifest.json'):
            raise SystemExit('Run test first')
        train(task)
