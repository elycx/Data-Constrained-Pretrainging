"""Shared-prefix M=1 runner. All LR, WD, data, budget and snapshot rules come from paper-v1."""
from pathlib import Path
import gc, fcntl, os, subprocess, sys, time, traceback
from grid import micro_options
from microbatch import probe, RetryProbe
import numpy as np
import torch
import campaign as cp
import engine as h
from engine import HOME, OUT, rt, read, save, logged, guard, sha, filehash
from store54 import free_cfs
from state import tasks, checkpoint, persist, resume, restore, ready, cache_file

JOB=os.environ.get('SLURM_JOB_ID',f'local-{os.getpid()}')
CODE=cp.CODE
assert HOME==cp.HOME and h.ROOT==cp.ROOT
assert h.recipe.VERSION=='paper-v1'

assert h.E==cp.rec.stride(cp.U)*240 and h.W==48000

def archive(meta):
    return Path(meta['prediction'])

def load_one(item,n):
    path=archive(item)
    assert path.name==item['sha256']+'.f32.zst' and path.stat().st_size==item['bytes']
    data=subprocess.run(['zstd','-q','-d','-c',str(path)],stdout=subprocess.PIPE,check=True).stdout
    values=np.frombuffer(data,np.uint8).reshape(4,n).T.copy().view('<f4').reshape(n)
    assert sha(values)==item['sha256']
    return values

def load(meta):
    return {k:load_one(meta[k],n) for k,n in h.SIZES.items()}

def store(rec,meta):
    for k,n in h.SIZES.items():
        x=rec[k]
        assert x.dtype==np.dtype('<f4') and x.shape==(n,)
        dig=meta[k]['sha256']
        root=HOME/'epoch_predictions'
        p=root/dig[:2]/(dig+'.f32.zst')
        if not p.exists():
            h.put(p,rt.compress(x))
        meta[k].update(prediction=str(p),bytes=p.stat().st_size)
        assert np.array_equal(x,load_one(meta[k],n))
    save(HOME/'epoch_predictions'/'index'/(sha(str(meta).encode())+'.json'),meta)
    return rec

h.load_prediction=load

def sources(d):
    return dict(source_sha256={'upstream/'+k:v for k,v in read(h.ROOT/'configs/data.json')['upstream'].items()})

def provenance():
    from inputs import checked_sources
    from hopper import identity
    return dict(recipe=h.recipe.VERSION,files=checked_sources(),data=h.verify(cp.U),
                runtime=identity(),U=cp.U,seed=cp.SEED,depth=cp.DEPTH_FILTER,torch=str(torch.__version__),models={
        str(d):dict(N=cp.rec.parameters(d),batch=cp.MICRO[d],
                    candidates=list(micro_options(d))) for d in cp.DEPTHS})

def validate(group):
    c=group[0][0]
    assert len({(v['depth'],v['seed'],v['U'],v['peak_lr_scale'],v['peak_wd']) for v,_ in group})==1
    paths=tasks(group)
    for v,b in group:
        seq=paths[v['id']]
        assert list(h.recipe.schedule(v,b['updates'],cp.U))==seq
        assert b['snapshots']==10+v['LI'] and b['last_snapshot_C']==b['C_actual']
        for t,a,end,epoch,role,beta,lr,wd,snap in seq:
            assert end-a==240 and end==t*240 and beta==(.95 if epoch<=10 else .97)
            if t<=200:assert (lr,wd)==(t/200,)*2 and not snap
            else:
                z=(t-201)%c['steps_per_epoch']
                assert (lr,wd)==h.recipe.epoch_rates(role,(z+1)/c['steps_per_epoch'])
                assert snap==(z==c['steps_per_epoch']-1)
    root=cp.tree(paths)
    def visit(node):
        ids,start,end,finished,kids=node
        assert all(paths[k][:end]==paths[ids[0]][:end] for k in ids)
        assert sorted(finished+[k for child in kids for k in child[0]])==sorted(ids)
        for kid in kids:visit(kid)
    visit(root)
    if len(group)==len(cp.LENGTHS)*len(cp.LEVELS):
        cp.check_full_tree(root)
    return paths,root

def check():
    assert not torch.cuda.is_available() and h.recipe.STABLE_WD==1
    ident=provenance()
    for d in cp.DEPTHS:
        batch=ident['models'][str(d)]['batch']
        ns=rt.namespace(d,2,batch)
        with torch.device('meta'):
            model=ns['GPT'](ns['GPTConfig'](n_layer=d,n_head=d,n_embd=64*d))
        assert ns['num_params'](d)==cp.rec.parameters(d)
        assert model.num_params()==cp.rec.parameters(d)+((d+1)//2)*32*d
        logged('MODEL',d,model.num_params(),batch,'accum',ns['grad_accum_steps'])
    loader=rt.trainer.Rows(cp.SEED)
    assert len(loader.tokens)==h.E*2048+1
    for i in (0,h.W,h.E-240,h.E,h.W+h.E):
        ids=loader.ids(i,240)
        assert len(set(ids))==240 and ids==rt.trainer.Rows(cp.SEED).ids(i,240)
        assert rt.targets_at(i+240)-rt.targets_at(i)==491520
    assert sorted(sum((loader.ids(j,240) for j in range(0,h.E,240)),[]))==list(range(h.E))
    first,_=cp.next_groups([])
    assert len(first)==4*(len(cp.DEPTHS) if cp.DEPTH_FILTER is None else 1)
    before=after=0
    for task in first:
        group=cp.configs(task)
        paths,root=validate(group)
        before+=sum(map(len,paths.values()))
        after+=cp.counts(root)
        save(HOME/'trees'/(task['key']+'.json'),root)
    test=np.linspace(-1,1,4096,dtype=np.float32)
    pack=rt.compress(test)
    assert subprocess.run(['zstd','-q','-d','-c'],input=pack,capture_output=True,check=True).stdout==test.view(np.uint8).reshape(-1,4).T.copy().tobytes()
    guard(HOME/'manifest.json',ident)
    cp.write(HOME/'preflight.ok',filehash(HOME/'manifest.json')+'\n')
    logged('PASS',h.recipe.VERSION,cp.U,'steps',before,after,'candidate epochs',(after-len(first)*cp.rec.WARMUP)//cp.rec.stride(cp.U),'free',free_cfs(HOME))

class ContinueTask(Exception):pass

def run(task):
    assert JOB!='preflight' and torch.cuda.device_count()==1 and os.environ['CIM_WEIGHT_DEVICE']=='cuda'
    key=task['key']
    lock=h.lock(HOME/f'group_{key}.lock')
    assert read(HOME/'manifest.json')==provenance()
    if free_cfs(HOME)<50_000_000_000:
        raise RuntimeError("Need at least 50 GB of free space per new optimizer group")
    rt.check_sources(sources(task['depth']))
    group=cp.configs(task)
    paths,root=validate(group)
    budgets={c['id']:b for c,b in group}
    c=group[0][0]
    limit=cp.counts(root)
    deadline=min(time.time()+23*3600,int(os.environ.get('SLURM_JOB_END_TIME','9999999999'))-1200)
    if deadline<=time.time()+60:
        raise RuntimeError('Use a longer GPU allocation, at least 20 minutes are reserved for saving')
    spec=dict(seed=cp.SEED,depth=c['depth'],N=c['N'],wd=c['peak_wd'],lr_multiplier=c['peak_lr_scale'],transfer_epochs=2)
    from hopper import self_test
    manifest=filehash(HOME/'manifest.json')
    def attempt(batch):
        if (HOME/'STOP').exists():raise SystemExit('Paused')
        logged('START',JOB,key,task,torch.cuda.get_device_name(),batch,limit)
        bundle=rt.build(spec,batch)
        arrays=h.prepare_arrays(bundle[-1])
        report=self_test(bundle,arrays,h,dict(c,device_batch=batch),batch)
        return bundle,arrays,report
    try:
        batch,(bundle,arrays,report)=probe(HOME,c['depth'],manifest,JOB,attempt,torch.cuda.OutOfMemoryError)
    except RetryProbe as exc:
        traceback.print_exc()
        logged('RETRY GPU SELFTEST',exc)
        os.execv(sys.executable,[sys.executable,'-B',*sys.argv])
    model,opt,compiled,loader=bundle
    report.update(job=JOB,task=key,manifest=manifest)
    save(HOME/'selftest'/f'{key}-{JOB}.json',report)
    logged('GPU SELFTEST PASS',report)
    for config,b in group:
        config['device_batch']=batch
        guard(OUT/config['id']/'config.json',dict(config=config,budget=b))
    want={name for name,b in budgets.items() if not ready(name,b)}
    if not want:return
    if (HOME/'STOP').exists():raise SystemExit('Paused')
    mu=[g for g in opt.param_groups if g['kind']=='muon']
    assert mu and all(g['beta2']==.95 and abs(g['initial_lr']-.08*c['peak_lr_scale'])<1e-12
                      and abs(g['initial_wd']-c['peak_wd'])<1e-12 for g in mu)
    adam=[g['betas'] for g in opt.param_groups if g['kind']=='adamw']
    completed=[]
    work=0
    def progress(ids,step,ns):
        info=dict(job=JOB,when=time.time(),work=work,limit=limit,step=step,branches=ids,
                  snapshots=ns,completed_this_job=completed,peak_gpu_GB=torch.cuda.max_memory_allocated()/1e9)
        save(HOME/'progress'/(key+'.json'),info)
        logged('PROGRESS',key,work,limit,step,ns,round(info['peak_gpu_GB'],2))
    def visit(node,trace,bank,snaps):
        nonlocal work
        ids,start,end,finished,kids=node
        if not want.intersection(ids):
            work+=cp.counts(node)
            return
        assert len(trace)==start
        slot='n'+sha(str(ids).encode())[:16]
        saved=resume(key,slot,ids,bundle,start,end)
        if saved:
            trace,bank,snaps=saved
            work+=len(trace)-start
            start=len(trace)
            assert all(t[:7]==[q[0],q[2],q[3],q[4],q[5],q[6],q[7]] for t,q in zip(trace,paths[ids[0]]))
            assert [v['step'] for v in snaps]==[q[0] for q in paths[ids[0]][:start] if q[-1]]
            progress(ids,start,len(snaps))
        for step,a,b,epoch,role,beta,lr,wd,emit in paths[ids[0]][start:end]:
            assert step==len(trace)+1 and a==(trace[-1][1] if trace else 0)
            for g in mu:g['momentum']=beta
            loss=rt.train_step(model,opt,compiled,loader,batch,a,b,lr,wd)
            assert abs(opt._muon_momentum_t.item()-beta)<1e-7
            assert [g['betas'] for g in opt.param_groups if g['kind']=='adamw']==adam
            h.confirm_steps(opt,step)
            work+=1
            trace.append([step,b,epoch,role,beta,lr,wd,loss])
            if emit:
                rec=h.evaluate(bundle,arrays)
                meta=dict(step=step,rows=b,flops=h.recipe.cost(c['N'],cp.U,step),epoch=epoch,
                          role=role,train_nll=loss,job=JOB,shared_by=ids)
                for name,x in rec.items():
                    meta[name]=dict(sha256=sha(x),nll=-float(x.mean(dtype=np.float64)),tokens=x.size)
                bank.append(store(rec,meta))
                snaps.append(meta)
                logged('SNAPSHOT',epoch,role,step,len(snaps),meta['val']['nll'])
            if step==1 or step%100==0 or step==end:progress(ids,step,len(snaps))
            if time.time()>=deadline or (HOME/'STOP').exists():
                persist(key,slot,bundle,ids,trace,bank,snaps)
                progress(ids,step,len(snaps))
                raise ContinueTask
            if step%1000==0 and step-start>=450 and end-step>=350:
                persist(key,slot,bundle,ids,trace,bank,snaps)
        if not saved or start<end:
            persist(key,slot,bundle,ids,trace,bank,snaps)
        for name in finished:
            if name not in want:continue
            budget=budgets[name]
            folder=OUT/name
            assert len(trace)==end==budget['updates'] and len(snaps)==budget['snapshots']
            assert trace[-1][1]==budget['rows'] and all(name in r['shared_by'] for r in snaps)
            seq=[dict(s,origin=name) for s in snaps]
            save(folder/'trace.json',trace)
            save(folder/'snapshots.json',seq)
            gc.collect();torch.cuda.empty_cache()
            with torch.random.fork_rng(devices=[0]):
                result=h.score(folder/'M1',budget,bank,seq)
            gc.collect();torch.cuda.empty_cache()
            assert ready(name,budget)
            completed.append(name)
            logged('ENSEMBLE SAVED',name,result['dev_nll'],result['test_nll'],result['gap'])
            progress(ids,end,len(seq))
            with (HOME/'campaign.lock').open('a') as fp:
                fcntl.flock(fp,fcntl.LOCK_EX)
                cp.report()
        for j,child in enumerate(kids):
            if j and want.intersection(child[0]):
                # Restore the fork point before taking a different schedule branch.
                trace,bank,snaps=resume(key,slot,ids,bundle,node[1],end)
            visit(child,trace.copy(),bank.copy(),snaps.copy())
        p=cache_file(key,slot)
        if p.is_file() and not p.is_symlink():p.unlink()
    progress(root[0],0,0)
    visit(root,[],[],[])
    assert work==limit and set(completed)==want
    assert all(ready(k,b) for k,b in budgets.items())
    logged('VERIFIED',key,len(budgets))
