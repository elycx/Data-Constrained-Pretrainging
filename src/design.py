"""M=1 only. Local tables and schedule checks, no job submission."""
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parents[1]/'configs'
from reuse import geometry, positions, paths, stats
from search import FIRST, multiplier, adjacent
from training_recipe import WARMUP_END_WD, STABLE_WD, schedule, cost, parameters
from grid import DEPTHS, LENGTHS, LEVELS, LR_SHIFT
import argparse, os, importlib


def fitted_center(u,d):
    # Keep the original reference, including the 20M anchor.
    source=Path(__file__).resolve().parents[1]/'analysis/joint/coefficients.csv'
    with source.open(encoding='utf-8-sig') as f:
        coef={r['target']:r for r in csv.DictReader(f) if r['sample']=='strict' and r['model']=='UN'}
    def predict(name):
        r=coef[name]
        base={'eLR':.31910171122855335,'WD':1.4433418793265989}[name] if u==20 else float(r['center'])*(u/10)**float(r['U_M'])
        return base*(parameters(d)/64806912)**float(r['N'])
    wd=predict('WD')
    return predict('eLR')/wd,wd


def center(u,d):
    eta,wd=fitted_center(u,d)
    return eta*LR_SHIFT[u],wd/LR_SHIFT[u]


def save(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def reference(u):
    # arXiv:2610.37842v1, Sec 6.2 and printed Eq. (3), M=1 only.
    U = u*10**6
    C = 1.4e4*U**1.9
    def loss(r):
        n = C/(6*U*r)
        return 2.18+165/n**.298+1759/(U*r)**.408+117*(r-1)**.0791*(n/U**3.04)**.162
    r = min(range(2,1025,2),key=loss)
    return dict(U_M=u, C_reference_proxy=C, estimated_R=r, implied_N=C/(6*U*r),
                twice_R=2*r)


def grid(mode, u):
    records = []
    for d in DEPTHS[u]:
        n,row,e,s,w = geometry(u,d)
        lr0,wd0 = center(u,d)
        for t,li in enumerate(LENGTHS[u]):
            ij = set(FIRST)
            if mode != 'first4':
                corner = FIRST[t] if mode=='split7' else (1,1)
                block = adjacent(FIRST,corner)
                ij.update(block)
                if mode=='same10':
                    ij.update(adjacent(block,(2,2)))
            for a,(i,j) in product(LEVELS[u], sorted(ij)):
                k = Fraction(a,100*(li-1))
                de = positions(li,a)
                eta,wd = lr0*multiplier(i),wd0*multiplier(j)
                g = f'U{u}_D{d}_paper_v1_i{i}_j{j}'
                key = f'{g}_k{k.numerator}_{k.denominator}'
                records.append(dict(setting=f'{key}_I{li}',trajectory=key,prefix_group=g,
                    U_M=u,depth=d,N=n,M=1,LS=10,LI=li,A=a/100,q=1,
                    slope=float(k),exact_slope=f'{k.numerator}/{k.denominator}',
                    i=i,j=j,LR_multiplier=eta,peak_WD=wd,muon_peak_LR=.08*eta,eLR=eta*wd,
                    warmup=200,seed=0,beta_initial=.95,beta_interval=.97,resets=0,
                    warmup_end_wd_factor=WARMUP_END_WD,stable_wd_factor=STABLE_WD,
                    steps_per_epoch=s, effective_tokens=e*2048,
                    updates=200+s*(10+li),C=round((w+(10+li)*e)*row),
                    total_epoch_equiv=w/e+10+li,snapshots=10+li,decay_count=len(de),
                    last_snapshot_C=round((w+(10+li)*e)*row),decay_epochs=' '.join(map(str,de))))
    return records


def build(u):
    global OUT
    OUT=Path(__file__).resolve().parents[1]/'configs'/f'u{u}'
    OUT.mkdir(exist_ok=True)
    first=grid('first4',u)
    groups_count=len(FIRST)*len(DEPTHS[u])
    assert len(first)==groups_count*len(LENGTHS[u])*len(LEVELS[u])
    assert len(paths(first))==groups_count*(8 if u==80 else 6)
    save('initial_points.csv',first)
    save('initial_paths.csv',paths(first))
    save('paper_reference.csv',[reference(u)])
    save('cells.csv',[{k:r[k] for k in ('depth','N','LI','A','steps_per_epoch','updates',
                'total_epoch_equiv','C','snapshots','decay_count','decay_epochs')}
                for r in first if r['i']==r['j']==0])
    save('costs.csv',[dict(mode=mode,**stats(grid(mode,u)))
                       for mode in ('first4','same7','same10','split7')])
    os.environ.update(LS_U=str(u),LS_SEED='0',LS_RUNS=str(OUT.parents[1]/'runs'))
    cp=importlib.reload(sys.modules['campaign']) if 'campaign' in sys.modules else importlib.import_module('campaign')
    groups=[]
    for index,task in enumerate(cp.next_groups([])[0],1):
        configs=cp.configs(task)
        c=configs[0][0]
        tree=cp.tree({b['id']:list(schedule(a,b['updates'],cp.U)) for a,b in configs})
        updates=cp.counts(tree)
        groups.append(dict(index=index,task=task['key'],U_M=u,depth=c['depth'],N=c['N'],
            i=c['i'],j=c['j'],LR_multiplier=c['peak_lr_scale'],peak_WD=c['peak_wd'],
            eLR=c['elr'],steps_per_epoch=c['steps_per_epoch'],microbatch=c['device_batch'],scores=len(configs),
            training_updates=updates,shared_C=cost(c['N'],cp.U,updates)))
    assert abs(sum(r['shared_C'] for r in groups)-stats(first)['train_flops_shared'])<=len(groups)
    save('first_wave.csv',groups)
    print(u, len(groups), 'groups',sum(r['training_updates'] for r in groups),'updates',stats(first))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--u',type=int,choices=DEPTHS)
    args=parser.parse_args()
    for size in ([args.u] if args.u else DEPTHS):
        build(size)
