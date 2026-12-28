"""Alternating CPU component trials. Neither Slurm nor GPU execution is used."""
from lab import *
from tempfile import TemporaryDirectory
from statistics import median
from time import perf_counter
from contextlib import nullcontext
import subprocess

def experiment(fn,reps=6):
    times=[[],[]]
    truth=None
    for i in range(reps+1):
        for new in ((0,1) if i%2==0 else (1,0)):
            elapsed,value=fn(new)
            if truth is None: truth=value
            assert truth==value
            if i: times[new].append(elapsed)
    a,b=map(median,times)
    return dict(old_s=times[0],new_s=times[1],old_median_s=a,new_median_s=b,speedup=a/b,output=truth)

def attention(w):
    torch.manual_seed(2026)
    model,ns=model_for(w.rt,2048)
    original=ns['flash_attn_func']
    masks=fastpath.cache_masks(model)
    assert sorted(masks)==[1024,2048]
    qkv=[torch.randn(1,2048,1,64,requires_grad=True) for _ in range(3)]
    grad=torch.randn_like(qkv[0])
    def trial(new):
        fn=ns['flash_attn_func'] if new else original
        result=[]
        start=perf_counter()
        for win in (1024,2048):
            y=fn(*qkv,(win,0))
            result.append((y,torch.autograd.grad(y,qkv,grad)))
        return perf_counter()-start,bits(result)
    return experiment(trial)

def storage(w,base):
    st=sys.modules['state']
    full=dict(w.h.SIZES)
    c,_=cp.point(10,65,30,0,0)
    bundle=tiny(w,True,c)
    w.h.prepare_arrays(bundle[-1])
    w.rt.train_step(*bundle,30,0,240,.005,.005)
    w.h.SIZES=full
    rng=np.random.default_rng(72)
    rec={k:-np.abs(rng.standard_normal(n,dtype=np.float32)) for k,n in full.items()}
    # Use an independent fixed CPU task for both variants. Do not simulate GPU throughput.
    data=np.memmap(DATA/'train.bin',mode='r',dtype=np.uint16)[:cp.U]
    def work():
        d=hashlib.sha256()
        for _ in range(10): d.update(data)
        return d.hexdigest()
    def io_trial(new):
        with TemporaryDirectory(dir=base) as tmp,patch.object(w,'HOME',Path(tmp)):
            s={}
            start=perf_counter()
            with fastpath.Writer(w.store,lambda _:None) if new else nullcontext() as writer:
                if new: writer.submit(rec,s)
                else:
                    for name,x in rec.items():
                        s[name]=dict(sha256=w.sha(x),nll=-float(x.mean(dtype=np.float64)),tokens=x.size)
                    w.store(rec,s)
                checksum=work()
            elapsed=perf_counter()-start
            for k in full:
                s[k]['zstd_sha']=w.filehash(Path(s[k].pop('prediction')))
            return elapsed,bits((s,checksum))
    mixed=experiment(io_trial)
    w.h.save(w.HOME/'manifest.json',dict(cpu=True))
    meta={}
    with fastpath.Writer(w.store,lambda _:None) as writer: writer.submit(rec,meta)
    ids=['a','b']
    args=('4'*16,'n'+'5'*16)
    st.persist(*args,bundle,ids,[[1]],[rec],[meta])
    def restore(new):
        # A miss uses the original fully verified disk path.
        with patch.object(st,'forks',st.forks if new else fastpath.ForkCache(0)):
            start=perf_counter()
            tr,bank,snaps=st.resume(*args,ids,bundle,0,1)
            elapsed=perf_counter()-start
            return elapsed,bits((tr,bank,bundle[0].state_dict(),bundle[1].state_dict()))
    resume=experiment(restore)
    assert st.forks.hits==7
    return dict(snapshot_plus_cpu_hash=mixed,one_snapshot_restore=resume,token_counts=full,
                model_checkpoint_bytes=st.cache_file(*args).stat().st_size)

if __name__=='__main__':
    with TemporaryDirectory(dir=LAB) as tmp:
        w=load(True,Path(tmp))
        report=dict(attention=attention(w),**storage(w,Path(tmp)))
        report.update(torch=str(torch.__version__),threads=torch.get_num_threads(),
                      patch=hashlib.sha256((HERE/'candidate.patch').read_bytes()).hexdigest(),
                      zstd=subprocess.check_output(['zstd','--version'],text=True).strip())
        (RESULT/'bench.json').write_text(json.dumps(report,indent=2)+'\n')
        for name,v in report.items():
            if isinstance(v,dict) and 'speedup' in v:
                print(name,v['old_median_s'],v['new_median_s'],v['speedup'])
