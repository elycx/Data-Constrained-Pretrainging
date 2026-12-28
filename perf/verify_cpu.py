"""Exercise the original DFS, restart, snapshot and scoring code in temporary directories."""
from lab import *
from tempfile import TemporaryDirectory
from time import perf_counter
import scipy

def run(new,root,reference=None):
    w=load(new,root)
    h=w.h
    group=[cp.point(10,65,a,0,0) for a in (30,50)]
    paths,_=w.validate(group)
    # Truncate after one full divergent epoch. No real result or budget is exported.
    shared=cp.tree(paths)[2]
    stop=shared+cp.rec.stride(cp.U)
    paths={k:p[:stop] for k,p in paths.items()}
    for c,b in group:
        b.update(updates=stop,rows=stop*240,snapshots=(stop-200)//40,
                 last_snapshot_C=h.recipe.cost(c['N'],cp.U,stop),C_actual=h.recipe.cost(c['N'],cp.U,stop))
    tree=cp.tree(paths)
    assert len(tree[-1])==2
    w.validate=lambda g:(paths,tree)
    w.provenance=lambda:dict(cpu_fixture=True)
    h.lock=lambda p:None
    h.save(root/'manifest.json',w.provenance())
    w.free_cfs=lambda p:10**11 # skip production quota gate for isolated tiny fixture
    w.rt.check_sources=lambda plan:None
    bundle=tiny(w,new,group[0][0])
    model,opt,_,loader=bundle
    w.rt.build=lambda spec,batch:bundle
    history=[]
    def before(opt,args,kwargs):
        history.append({'grads':bits([p.grad for p in model.parameters()])})
    opt.register_step_pre_hook(before)
    original=w.rt.train_step
    def observe(*args):
        loss=original(*args)
        i=len(history)-1
        item=history[i]
        item.update(model=bits(model.state_dict()),optimizer=bits(opt.state_dict()),
                    rng=bits((torch.get_rng_state(),np.random.get_state(),random.getstate())),
                    loss=bits(loss),ids=bits(loader.ids(args[5],240)))
        if reference is not None:
            for k in item:
                assert reference[i][k]==item[k],(i+1,k)
        if (i+1)%200==0: print('candidate' if new else 'reference',i+1,flush=True)
        return loss
    w.rt.train_step=observe
    start=perf_counter()
    with patch.object(cp,'configs',return_value=group),patch.object(cp,'report',lambda:None):
        w.run(dict(key='1'*16,depth=10))
    elapsed=perf_counter()-start
    assert len(history)==cp.counts(tree)
    if new: assert sys.modules['state'].forks.hits==1
    results=[]
    for c,b in group:
        folder=w.OUT/c['id']
        r=h.read(folder/'M1/result.json')
        for snap in r['snapshots']:
            for split in h.SIZES:
                info=snap[split]
                assert h.sha(w.load_one(info,h.SIZES[split]))==info['sha256']
                info.pop('prediction')
        for entry in r['tokens'].values():
            assert entry['path'] and h.filehash(Path(entry.pop('path')))==entry['sha256']
        r.pop('job')
        assert set(s['role'] for s in r['snapshots'])=={'initial','stable','decay'}
        results.append(dict(score=bits(r),trace=h.filehash(folder/'trace.json'),
                            snapshots=bits(r['snapshots']),weights=bits(r['weights']),tokens=bits(r['tokens'])))
    return history,results,elapsed,shared,stop

if __name__=='__main__':
    with TemporaryDirectory(dir=LAB) as tmp:
        a,x,ta,shared,stop=run(False,Path(tmp)/'old')
        b,y,tb,_,_=run(True,Path(tmp)/'new',a)
        assert a==b and x==y
        report=dict(result='PASS CPU eager fixture only',torch=str(torch.__version__),numpy=np.__version__,
                    scipy=scipy.__version__,python=sys.version,patch=hashlib.sha256((HERE/'candidate.patch').read_bytes()).hexdigest(),
                    train_sha256=inputs.REF['nested']['sha256']['20'],T=T,vocab=V,depth=2,width=32,global_rows=240,micro=30,
                    rows_calib=128,rows_val=256,shared_steps=shared,steps_per_path=stop,executed_per_version=len(a),
                    snapshots_per_path=(stop-200)//40,old_seconds=ta,candidate_seconds=tb,
                    step_digests={k:bits([v[k] for v in a]) for k in a[0]},branches=x)
        (RESULT/'trajectory.json').write_text(json.dumps(report,indent=2)+'\n')
        print('PASS',len(a),shared,stop,ta,tb)
