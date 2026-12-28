"""CPU equivalence, isolation, failure propagation and restart tests."""
from lab import *
import io
from tempfile import TemporaryDirectory
from grid import MICRO

def invariants(tmp):
    out={}
    for m,b in MICRO.items():
        rows=cp.rec.stride(m*10**6)*240
        loader=object.__new__(cp.rec.FullBatchRows)
        loader.rows,loader.seed,loader.epoch,loader.perm=rows,7,-1,None
        baseline=object.__new__(cp.rec.FullBatchRows)
        baseline.__dict__.update(loader.__dict__)
        n=0
        for i in range(0,3*rows,240):
            if i==rows+240: loader.epoch,loader.perm=-1,None
            ids=loader.ids(i,240)
            expected=baseline.ids(i,240)
            dev=fastpath.device_rows(loader,i,ids,'cpu')
            for j in range(0,240,b):
                assert dev[j:j+b].tolist()==expected[j:j+b]
                n+=1
        out[str(m)]=dict(rows=rows,micro=b,compared_microbatches=n)
    for n in (8,10,30):
        for dtype in (torch.float32,torch.bfloat16):
            for trial in range(50):
                parts=list(torch.randn(n,dtype=dtype).unbind())
                if trial==0:
                    parts[:4]=[torch.tensor(v,dtype=dtype) for v in (1e20,1.,-1e20,-0.)]
                loss=0.
                for part in parts: loss+=float(part.detach())
                assert bits(loss)==bits(fastpath.ordered_loss(parts))
    out['ordered_sums']=300
    # CPU tests exercise the cache key and directory policy, never start a GPU compiler.
    base=tmp/'compile'
    scope={'depth':10,'batch':30,'torch':'test','driver':'test','sha256':'test','sm':90}
    paths=fastpath.cache_dirs(base,scope)
    marker=Path(paths['TORCHINDUCTOR_CACHE_DIR'])/'test'
    marker.write_bytes(b'present')
    assert fastpath.cache_dirs(base,dict(reversed(scope.items())))==paths and marker.read_bytes()==b'present'
    for k in scope:
        new=fastpath.cache_dirs(base,{**scope,k:'different'})
        assert all(v!=new[a] for a,v in paths.items())
    assert fastpath.configure_cache(BASE,20_000_000,10,30) is None
    out['cache_scope_changes']=len(scope)
    errors=[]
    for explicit in (True,False):
        try:
            with fastpath.Writer(lambda *_: (_ for _ in ()).throw(OSError('test write failed')),lambda m:None) as writer:
                writer.submit({'calib':np.ones(8,dtype='<f4')},{})
                if explicit: writer.flush()
        except OSError as exc: errors.append(str(exc))
    assert errors==['test write failed']*2
    out['writer_failures_propagated']=len(errors)
    return out

def recovery(tmp):
    w=load(True,tmp)
    st=sys.modules['state']
    c,b=cp.point(10,65,30,0,0)
    bundle=tiny(w,True,c)
    arr=w.h.prepare_arrays(bundle[-1])
    w.h.save(tmp/'manifest.json',dict(test=True))
    args=('2'*16,'n'+'3'*16)
    ids=['test1','test2']
    loss=w.rt.train_step(*bundle,30,0,240,.005,.005)
    meta={}
    with fastpath.Writer(w.store,lambda _:None) as writer:
        rec=writer.submit(w.h.evaluate(bundle,arr),meta)
    st.persist(*args,bundle,ids,[[loss]],[rec],[meta])
    path=st.cache_file(*args)
    def restore():
        tr,bank,info=st.resume(*args,ids,bundle,0,1)
        assert bits(bank)==bits([rec]) and tr==[[loss]] and info==[meta]
        l=w.rt.train_step(*bundle,30,240,480,.01,.01)
        return bits((l,bundle[0].state_dict(),bundle[1].state_dict(),torch.get_rng_state()))
    a=restore()
    assert st.forks.hits==1
    # Simulate a changed archive without changing its bytes. Force disk verification.
    p=Path(meta['val']['prediction'])
    t=p.stat().st_mtime_ns+10**9
    os.utime(p,ns=(t,t))
    assert restore()==a and st.forks.misses==1 and not st.forks.entries
    st.forks.clear()
    assert restore()==a and st.forks.misses==2
    # Corrupt the isolated file. The state SHA guard must reject it before loading.
    with path.open('r+b') as f:
        old=f.read(1)
        f.seek(0);f.write(bytes([old[0]^1]))
    try: restore()
    except AssertionError: pass
    else: raise AssertionError('damaged checkpoint accepted')
    # A fork larger than the configured limit is never retained.
    lru=fastpath.ForkCache(limit=5)
    lru.remember(path,io.BytesIO(b'123456'),[],[])
    assert not lru.entries
    lru.remember(path,io.BytesIO(b'123'),[],[])
    lru.remember(p,io.BytesIO(b'456'),[],[])
    assert list(lru.entries)==[p] and lru.size==3
    return dict(next_step=a,memory_hits=1,disk_reloads=2,corrupt_checkpoint_rejected=True,lru='PASS')

if __name__=='__main__':
    torch.manual_seed(314)
    with TemporaryDirectory(dir=LAB) as tmp:
        r=invariants(Path(tmp))
        r['resume']=recovery(Path(tmp)/'r')
        r['patch']=hashlib.sha256((HERE/'candidate.patch').read_bytes()).hexdigest()
        (RESULT/'components.json').write_text(json.dumps(r,indent=2)+'\n')
        print('PASS',r)
