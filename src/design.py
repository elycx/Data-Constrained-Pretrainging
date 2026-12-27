"""M=1 only. Local tables and schedule checks, no job submission."""
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parents[1]/'configs'
from reuse import SIZES, geometry, opt, positions, paths, stats, check_rank, groups
from search import FIRST, multiplier, adjacent
from training_recipe import WARMUP_END_WD, STABLE_WD, warmup_rates, epoch_rates
from training_recipe import schedule

LENGTHS = (65, 97, 129)
def levels(u):
    # U30 has resumable work on the original grid.
    return (30,40,60) if u==30 else (30,40,50)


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


def grid(mode, sizes=SIZES, lengths=LENGTHS, centers=opt):
    records = []
    for u,d in sizes:
        n,row,e,s,w = geometry(u,d)
        lr0,wd0 = centers(u,d)
        for t,li in enumerate(lengths):
            ij = set(FIRST)
            if mode != 'first4':
                corner = FIRST[t] if mode=='split7' else (1,1)
                block = adjacent(FIRST,corner)
                ij.update(block)
                if mode=='same10':
                    ij.update(adjacent(block,(2,2)))
            for a,(i,j) in product(levels(u), sorted(ij)):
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


def validate():
    for u in (20,30):
        base = dict(steps_per_epoch=u*10**6//491520,warmup_rows=48000)
        n,row,e,s,w = geometry(u,12)
        traces = {}
        for li,a in product(LENGTHS,levels(u)):
            sched = list(schedule(dict(base,LS=10,LI=li,A=a/100),200+(10+li)*s,u*10**6))
            assert len(sched)==200+(10+li)*s and sched[-1][2]==w+(10+li)*e
            assert [v[3] for v in sched if v[-1]] == list(range(1,11+li))
            assert [v[3]-10 for v in sched if v[-1] and v[4]=='decay'] == positions(li,a)
            for i,start,end,ep,role,beta,lr,wd,emit in sched:
                if i<=200:
                    assert (lr,wd)==warmup_rates(i) and beta==.95
                else:
                    x=((i-201)%s+1)/s
                    assert (lr,wd)==epoch_rates(role,x)
                    assert beta==(.95 if ep<=10 else .97)
            k = Fraction(a,100*(li-1))
            if k in traces:
                assert sched[:len(traces[k])] == traces[k]
            traces[k]=sched
        assert len(traces)==(6 if u==30 else 8)


def main():
    validate()
    references = [reference(u) for u in (20,25,30)]
    save('paper_reference.csv', references)
    print(references)
    first=grid('first4')
    assert len(first)==216 and len(paths(first))==168
    save('initial_points.csv',first)
    save('initial_paths.csv',paths(first))
    save('pilot_paths.csv',paths([r for r in first if r['depth']==12]))
    cells=[]
    for r in first:
        if r['i']==r['j']==0 and r['A']==.40:
            cells.append({k:r[k] for k in ('U_M','N','LI','total_epoch_equiv','C','steps_per_epoch','effective_tokens','updates')}
                         | {'A_percent':' '.join(map(str,levels(r['U_M']))),
                            'snapshot_counts':' '.join(str(10+r['LI']) for a in levels(r['U_M']))})
    assert len(cells)==18
    save('cells.csv',cells)
    costs=[]
    for mode in ('first4','same7','split7','same10'):
        records = grid(mode)
        if mode != 'first4':
            for u,d in SIZES:
                for block in groups([r for r in records if r['U_M']==u and r['depth']==d],'LI').values():
                    check_rank(block)
        for scope,sub in [('D12',[r for r in records if r['depth']==12]),('all',records)]:
            costs.append(dict(scope=scope,mode=mode,**stats(sub)))
            print(scope,mode,len(sub),costs[-1]['paths'], round(costs[-1]['shared_hours'],2))
    save('costs.csv',costs)


if __name__=='__main__':
    main()
