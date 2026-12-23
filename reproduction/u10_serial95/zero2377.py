"""Full 113 + 113 serial run with a single Muon beta override at the join."""
from serial import OUT, SRC, q, read, digest, atomic_json, plan, patch, os, sys, gc, fcntl
REF=OUT/'full113'
P=REF/'part1'
D=OUT/'zero2377'
B=D/'part2'
def config():
    base=plan(1)
    assert base==read(REF/'config.json')==read(REF/'complete.json')['config']
    a,b=base['parts']
    assert read(P/'complete.json')['config']==a
    pointer=read(P/'work/restart.json')
    assert pointer['update']==113 and pointer['row']==552384
    checkpoint=P/'work'/f"restart_{pointer['slot']}.pt"
    assert checkpoint.stat().st_size>10**9
    assert a['updates']==b['updates']==2376 and a['warmup_steps']==b['warmup_steps']==200
    assert b['seed']==1 and b['leading']==605 and b['row_offset']==0 and b['decays']==31
    ext=dict(b,key='zero2377_part2',checkpoint=str(checkpoint.relative_to(OUT)),trainer=digest(SRC/'zero_loop.py'),
        driver=digest(__file__),muon_override_step=2377,muon_override_value=0.,initial_adam_step=2376)
    return dict(base,key=D.name,parts=[a,ext],reset_after=None,join_after=113)
def run(c):
    import torch
    from cycle_grid import runtime as rt
    from zero_loop import train
    b=c['parts'][1]
    for k,v in b['data'].items():assert digest(q.data(b['U'])/f'{k}.bin')==v['sha256']
    if not (B/'complete.json').exists():
        train(b,B,B,prefix=P)
        gc.collect()
        torch.cuda.empty_cache()
    state=rt.saved_state(B)
    rec=read(B/'complete.json')
    assert state['completed']==113 and state['identity']==b==rec['config']
    assert {v['step'] for v in state['optimizer']['state'].values() if 'step' in v}=={4752}
    assert state['snapshots']==rec['snapshots'] and len(rec['snapshots'])==113
    dest=B/'last.pt'
    if not dest.exists():
        torch.save(state['model'],B/'last.tmp')
        (B/'last.tmp').replace(dest)
    weights=torch.load(dest,map_location='cpu',weights_only=True)
    assert all(torch.equal(weights[k],v) for k,v in state['model'].items())
    del state,weights
    a=read(P/'complete.json')['snapshots']
    seq=[dict(x,anchor=i,part=1 if i<=113 else 2) for i,x in enumerate(a+rec['snapshots'],1)]
    assert seq[:113]==read(REF/'complete.json')['snapshots'][:113]
    assert [x['role'] for x in seq]==c['stages'] and len(seq)==226
    assert all(v['adam_step']==2376+3+21*i for i,v in enumerate(seq[113:],1))
    audit=read(B/'boundary.json')['steps']
    assert len(audit)==201 and [v['global_step'] for v in audit if v['muon']==0.]==[2377]
    atomic_json(D/'complete.json',dict(config=c,snapshots=seq))
    original=rt.read_snapshot
    def fetch(path,split,row):return original(P if row['part']==1 else B,split,row)
    with patch.object(rt,'read_snapshot',fetch),patch.object(q.engine,'role',q.role):
        if not (D/'result.json').exists():q.engine.score(c,D,D,seq)
    r=read(D/'result.json')
    assert r['config']==c and len(r['weights'])==226 and r['gap']<=1e-7
    assert abs(sum(read(D/'rows.json'))/4882-r['validation_nll'])<1e-9
    print('ZERO VERIFIED',c['key'],r['validation_nll'],4752)
if __name__=='__main__':
    c=config()
    print(c['key'],c['flops'],c['updates'],c['parts'][1]['checkpoint'])
    if 'plan' in sys.argv:sys.exit(0)
    assert os.environ['SLURM_JOB_ID']
    B.mkdir(exist_ok=True)
    with (D/'lock').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (D/'config.json').exists():assert read(D/'config.json')==c
        else:atomic_json(D/'config.json',c)
        run(c)
