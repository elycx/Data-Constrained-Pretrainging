"""Paper prescriptions with both nominal and attention-aware compute accounting."""
import fcntl, os, sys, subprocess
from pathlib import Path
import cycle_budget_1e18 as law
import paper_u40_c5e18 as recipe
from cim_common import ROOT, digest, atomic_json
from paper_u40_c5e18 import read_json as read
HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'outputs/u10_refine'
BULK=Path('/cfs/homes/xcyle/project_artifacts/u10_refine')
DATA=ROOT/'reproduction/outputs/data'
PLAN=OUT/'paper.json'
law.U=recipe.U=10**7
law.BUDGET=10**18
def freeze():
    assert subprocess.check_output(['git','-C',str(ROOT/'upstream'),'rev-parse','HEAD'],text=True).strip()==recipe.PIN
    sources=[HERE/'paper.py',HERE/'paper.sh',Path(recipe.__file__),Path(law.__file__),recipe.UPSTREAM,recipe.UPSTREAM.with_name('score.py')]
    data=read(Path(read(OUT/'grid.json')['plan']))['data']
    jobs=[]
    for mode in ['nominal','matched']:
        for m in (1,2,3):
            choice=law.paper_choice(m)
            d,n=choice['depth'],choice['N']
            f=law.model(d)['row_flops']
            steps=law.U//recipe.GLOBAL_BATCH
            eff=steps*recipe.GLOBAL_BATCH
            nominal=6*n*law.U*m
            actual=f*(eff//2048)*m
            r=2*(law.BUDGET//(2*(nominal if mode=='nominal' else actual)))
            elr=float(f'{3.953e4 * law.U**-1.0141 * n**0.2735 * r**0.1199:.4g}')
            wd=float(f'{107.5 * law.U**-0.8702 * n**0.3978 * r**0.6600:.4g}')
            for s in range(m):
                spec=dict(name=f'{mode}-m{m}-s{s}',mode=mode,seed=s,M=m,U=law.U,C=law.BUDGET,
                          depth=d,N=n,width=d*64,base_epochs=r,steps_per_epoch=steps,base_steps=r*steps,
                          prefix_epochs=r//2,base_cycles=r//2,total_cycles=r//2,device_batch_size=48 if d==8 else 40,
                          warmup_steps=min(200,r*steps//10),elr=elr,wd=wd,lr_multiplier=elr/wd,
                          torch='2.10.0+cu130',effective_U=eff,nominal_C=r*nominal,attention_C=r*actual,
                          predicted_nll=law.paper_loss(n,r,m),paper_choice=choice)
                jobs.append(spec)
                if not s: print(mode,m,d,n,r,r*nominal,r*actual,elr,wd)
    plan=dict(upstream=recipe.PIN,fa3=recipe.FA3,data=data,jobs=jobs,
              source={str(a):digest(a) for a in sources})
    if PLAN.exists():assert read(PLAN)==plan
    else:atomic_json(PLAN,plan)
def train(i):
    plan=read(PLAN)
    cfg=plan['jobs'][i]
    for name,h in plan['source'].items():assert digest(Path(name))==h,name
    for name,v in plan['data'].items():assert digest(DATA/(name+'.bin'))==v['sha256']
    recipe.OUT=BULK/cfg['name']
    recipe.SEED=cfg['seed']
    recipe.DATA=DATA
    recipe.OUT.mkdir(exist_ok=True,parents=True)
    local=recipe.OUT/'plan.json'
    identity=dict(cfg=cfg,sha=digest(PLAN))
    with (recipe.OUT/'lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if local.exists():assert read(local)==identity
        else:atomic_json(local,identity)
        print('JOB',os.environ['SLURM_JOB_ID'],cfg)
        recipe.train(cfg,'base')
        points=recipe.snapshots(cfg)
        assert len(points)==cfg['base_cycles']
        atomic_json(OUT/cfg['name']/'completed.json',dict(identity=identity,job=os.environ['SLURM_JOB_ID'],snapshots=points))
if __name__=='__main__':
    if sys.argv[1]=='prepare':freeze()
    elif sys.argv[1]=='train':train(int(os.environ['SLURM_ARRAY_TASK_ID']))
    else:raise SystemExit(2)
