"""One model, one optimizer restart, 226 snapshots, joint calibration within each run."""
from pathlib import Path
from fractions import Fraction
from unittest.mock import patch
import sys,os,math,gc,fcntl
import q1_joint as q
from q1_joint import read,digest,atomic_json
SRC=Path(__file__).resolve().parent
OUT=q.OUT.parent/'serial95'
PAIR=q.OUT.parent/'q1_pair'
def plan(index):
    assert index in (1,2)
    key=['full113','stretch90'][index-1]
    half=q.config('half',9,115,82,90,35)
    q.verify(half)
    assert (half['leading'],half['E'],half['epochs'],half['first'],half['decays'])==(605,4883,113,47,31)
    for i in (0,1):
        assert read(PAIR/f'seed{i}/complete.json')['config']==dict(half,key=f'seed{i}',seed=i)
    E=half['E']
    prefix=half['stages'][:46]
    cnt=0
    tail=[]
    freq=Fraction(0)
    y=Fraction(35,100)
    for j in range(1,91):
        x=y+(1-y)*Fraction(j,90)
        freq+=Fraction(9,10)*(x-y)/(1-y)
        decay=freq>cnt
        cnt+=decay
        tail.append('decay' if decay else 'stable')
    assert cnt==41 and tail[0]=='decay' and len(prefix)==46
    parts=[]
    for seed in (0,1):
        stages=half['stages'] if index==1 else (prefix if not seed else [])+tail
        lead=605 if index==1 else (0 if seed else 1210)
        skip=index==2 and seed==1
        offset=605+46*E if skip else 0
        rows=lead+len(stages)*E
        flops=half['flops']//half['rows']*rows
        parts.append(dict(half,seed=seed,key=key+f'_part{seed+1}',epochs=len(stages),stages=stages,
            first=stages.index('decay')+1,decays=stages.count('decay'),leading=lead,row_offset=offset,
            warm=0 if skip else 10,warmup_steps=0 if skip else 200,rows=rows,flops=flops,
            updates=math.ceil(lead/240)+21*len(stages),muon_momentum=.95,muon_beta2=.95,
            x_rule='original' if index==1 else 'y+(1-y)*j/90, j=1..90, restart accumulator',
            trainer=digest(SRC/'loop.py'),driver=digest(__file__)))
    assert [p['epochs'] for p in parts]==([113,113] if index==1 else [136,90])
    assert [p['updates'] for p in parts]==([2376,2376] if index==1 else [2862,1890])
    assert sum(p['rows'] for p in parts)==1104768
    assert sum(p['flops'] for p in parts)==2*half['flops']==999998789114658816
    return dict(key=key,parts=parts,epochs=226,reuse=0,stages=parts[0]['stages']+parts[1]['stages'],
        flops=2*half['flops'],updates=4752,U=half['U'],N=half['N'],depth=9,reset_after=parts[0]['epochs'])
def stage(p,d,weights):
    import torch
    from cycle_grid import runtime as rt
    from loop import train
    d.mkdir(exist_ok=True)
    if weights:
        p=dict(p,initial_sha256=digest(weights))
    if not (d/'complete.json').exists():
        train(p,d,d,initial_weights=weights)
        gc.collect()
        torch.cuda.empty_cache()
    rec=read(d/'complete.json')
    s=rec['snapshots']
    assert rec['config']==p and len(s)==p['epochs']
    assert [v['role'] for v in s]==p['stages'] and all(x['momentum']==.95 for x in s)
    state=rt.saved_state(d)
    assert state['identity']==p and state['snapshots']==s and state['completed']==p['epochs']
    assert {v['step'] for v in state['optimizer']['state'].values() if 'step' in v}=={p['updates']}
    assert rt.restart_pointer(d)['row']==p['row_offset']+p['rows']
    if weights:
        a=read(d/'boundary.json')
        assert a['weights']==p['initial_sha256'] and a['optimizer_states']==0 and a['data_seed']==1
    dest=d/'last.pt'
    if not dest.exists():
        torch.save(state['model'],d/'last.tmp')
        (d/'last.tmp').replace(dest)
    restored=torch.load(dest,weights_only=True,map_location='cpu')
    assert all(torch.equal(restored[k],v) for k,v in state['model'].items())
    print('STAGE AUDITED',p['key'],len(s),p['updates'],p['decays'])
    return dest,s
def run(c):
    from cycle_grid import runtime as rt
    d=OUT/c['key']
    for k,v in c['parts'][0]['data'].items():
        assert digest(q.data(c['U'])/f'{k}.bin')==v['sha256']
    w,a=stage(c['parts'][0],d/'part1',None)
    _,b=stage(c['parts'][1],d/'part2',w)
    seq=[dict(x,anchor=i,part=1 if i<=len(a) else 2) for i,x in enumerate(a+b,1)]
    assert [x['role'] for x in seq]==c['stages']
    atomic_json(d/'complete.json',dict(config=c,snapshots=seq))
    original=rt.read_snapshot
    def fetch(path,split,row):
        return original(d/f"part{row['part']}",split,row)
    with patch.object(rt,'read_snapshot',fetch),patch.object(q.engine,'role',q.role):
        if not (d/'result.json').exists():q.engine.score(c,d,d,seq)
    r=read(d/'result.json')
    assert r['config']==c and len(r['weights'])==226 and r['gap']<=1e-7
    assert abs(sum(read(d/'rows.json'))/4882-r['validation_nll'])<1e-9
    print('SERIAL VERIFIED',c['key'],r['validation_nll'])
if __name__=='__main__':
    if sys.argv[1]=='plan':
        for i in (1,2):
            c=plan(i)
            print(c['key'],c['flops'],[(x['epochs'],x['leading'],x['row_offset'],x['updates'],x['first'],x['decays'],x['warmup_steps']) for x in c['parts']])
    else:
        assert os.environ['SLURM_JOB_ID']
        c=plan(int(sys.argv[1]))
        d=OUT/c['key']
        d.mkdir(exist_ok=True)
        with (d/'lock').open('a+') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (d/'config.json').exists():assert read(d/'config.json')==c
            else:atomic_json(d/'config.json',c)
            run(c)
