import csv, hashlib, json, math, os, subprocess
from pathlib import Path

SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[1]
OUT=ROOT/"reproduction/outputs/u20_d13_ddss_3e18"
OLD=OUT.with_name("u20_cycle_grid_d12d14_c3e18_peak105")
PREV=OUT.with_name("u20_d13_fixed_prefix_cycle30_search")
CAP=180000
E=9766
BASE=dict(peak=1.05,floor=.08,power=1.,dwd0=.7,dwd1=1.,slr=1.05,swd=.85,
          trend=1.,wdtrend=1.,second=1.,cosine=0.,slope=0.)
def read(p):
    return json.loads(p.read_text())
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(p)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def rates(p,n,f):
    # n is the zero-based post-prefix epoch. Freeze trends after 60 epochs.
    t=min(n/59,1.)
    w=1+(p['wdtrend']-1)*t
    g=1+(p['trend']-1)*t
    if n%4>=2:
        return p['slr']*g*(1+p['slope']*((n%4-2+f)-1)),p['swd']*w
    peak=p['peak']*g*(p['second'] if n%4==1 else 1.)
    r=(1-f)**p['power']
    r+=p['cosine']*((1+math.cos(math.pi*f))/2-r)
    return p['floor']+(peak-p['floor'])*r,(p['dwd0']*(1-f)+p['dwd1']*f)*w
def freeze():
    orig=read(PREV/'plan.json')
    grid=read(OLD/'plan.json')
    group=next(g for g in grid["groups"] if g["name"]=="d13-r35")
    s=orig["spec"]
    for k in ("prefix_rows","row_flops","depth","lr_multiplier","wd","seed","N","decode_flops"):
        assert group[k]==s[k],k
    assert s['prefix_rows']==35*E and Path(orig['prefix']['path']).stat().st_size==orig['prefix']['size']
    rows=3*10**18//s['row_flops']
    assert rows==group['budgets'][-1]['rows'] and (rows-s["prefix_rows"])//E==113
    src=orig['source_sha256'].copy()
    for name in ('spec.py','worker.py','run.sh'):
        src[str((SRC/name).relative_to(ROOT))]=sha(SRC/name)
    assert all(sha(ROOT/p)==v for p,v in src.items())
    plan={k:orig[k] for k in ('spec','prefix','data','torch','git')}
    plan.update(source_sha256=src,old_plan=sha(OLD/'plan.json'),prefix_plan=sha(PREV/'plan.json'),
                group=group,rows=rows,flops=rows*s['row_flops'],gpu_seconds_cap=CAP,
                inference_budgets=grid["inference_budgets"],screen=28,confirm=60,
                selection='All complete decay endpoints, joint simplex fit on calibration. Validation is held out. Finite I uses historical greedy.',
                tail='Charge remaining partial epoch at the scheduled rate. No extra checkpoint candidate.')
    if (OUT/'plan.json').exists(): assert read(OUT/'plan.json')==plan
    else:save(OUT/'plan.json',plan)
    return plan
if __name__=="__main__":
    p=freeze()
    print(p['flops'],p['rows'],divmod(p['rows']-35*E,E))
