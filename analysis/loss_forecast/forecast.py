"""Rebuild the CSVs from the three frozen local score summaries. Python 3.10+."""
from pathlib import Path
import json, csv, math
base=Path(__file__).resolve().parent
def load(name): return json.loads((base/name).read_text(encoding='utf8'))
def save(name,rows):
    with (base/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
old,cy,our=map(load,['legacy.json','cycle_pair.json','our_runs.json'])
import sys
sys.path.insert(0,str(base.parents[1]/"src"))
from training_recipe import parameters, stride, cost as paper_cost

def loss(u,d,r,m=1,printed=False):
    # Baron et al., arXiv:2610.37842, eq. 3. The second set is a sensitivity check.
    U=u*10**6
    N=parameters(d)
    E,A,a,B,b,P,de,k,g=(2.18,165,.298,1759,.408,117,.0791,.162,3.04) if printed else (
        2.17741418,165.117934,.298240347,1758.79431,.408406904,116.619062,.0791174131,.162307632,3.04389673)
    return E+A/N**a+B/(U*r)**b+P*(r-1)**de*(N/U**g)**k-192/N**.224/U**.137/r**.263*(1-1/m)**1.12
def frontier(u,c,printed=False):
    candidates=[]
    for d in range(6,25):
        epoch=6*parameters(d)*u*10**6
        # For fixed (N,R) the loss decreases as M increases.
        for r in range(2,1025,2):
            m=int(round(c*1e18))//(epoch*r)
            if m<1:break
            candidates.append((loss(u,d,r,m,printed),d,r,m,epoch*r*m))
    return min(candidates)
a,b=cy['summary.csv']
single=old['q1_muon_step_097/comparison.json']
pair=old['q1_muon_pair_097/comparison.json']
constant=old['q1_muon_constant_097/comparison.json']
beta=[]
def contrast(name,ref,other,ci):
    ref,other=float(ref),float(other)
    beta.append(dict(recipe=name,reference_095=ref,alternative=other,improvement=ref-other,
                     text_ci_low=-ci[1],text_ci_high=-ci[0],ppl_reduction_pct=100*(1-math.exp(other-ref))))
contrast('Baron_2seeds_step',a['val'],b['val'],cy['comparison.json']['ci95'])
contrast('q1_1seed_step',single['comparisons']['long']['validation'],single['validation'],single['comparisons']['long']['paired_text_ci95'])
contrast('q1_2seeds_step',old['q1_pair/comparison.json']['joint']['val'],pair['joint']['val'],pair['comparisons']['pair095']['ci95'])
contrast('q1_1seed_always_097',constant['comparisons']['long']['validation'],constant['validation'],constant['comparisons']['long']['paired_text_ci95'])
save('beta.csv',beta)
# Measure the level offset at known (U,N,R,M) rather than assuming zero bias in printed coefficients.
cp={r['arm']:float(r['validation_nll']) for r in old['independent_u20/comparison.csv']}
tab=old['u3040_law/report/validation_points.csv']
def ref30(c):
    rows=[r for r in tab if float(r['C'])==c*1e18]
    row=min(rows,key=lambda r:float(r['calibration_nll']))
    assert int(row['N'])==parameters(11) and int(row['k'])==19
    return float(row['validation_nll'])

refs={(10,2):(9,114,float(a['val'])),(20,2):(11,64,cp['ensemble64_m2']),
      (20,1):(11,64,(cp['single64_s0']+cp['single64_s1'])/2),
      (30,1):(11,39.045056,ref30(.8)),(30,2):(11,39.045056,ref30(1.6))}
def calc(u,c,printed=False):
    l,d,r,m,actual=frontier(u,c,printed)
    mm=1 if m==1 and (u,1) in refs else 2
    d0,r0,y=refs[u,mm]
    return y+l-loss(u,d0,r0,mm,printed), l, d,r,m,actual,mm
x={r['anchor']:r for r in our['base']}
def opt10(tag):
    return min([r for r in our['pilot'] if r['tag']==tag],key=lambda r:float(r['dev_nll']))
def pilot(tag):
    return next(float(r['val_nll']) for r in our['pilot'] if r['id']=='P005' and r['tag']==tag)
def alt20(c):
    rs=old['q1_joint/scores.csv']+old['u20_q10_tune/scores.csv']
    best=min([r for r in rs if int(r['U'])==20000000 and int(r['C'])==int(c*1e18)],key=lambda r:float(r['cal']))
    assert int(best['N'])==parameters(12)
    return float(best['val']),best['key']
results=[]
def add(u,c,kind,recipe,level,second=None):
    p,l,d,r,m,cost,ref=calc(u,c)
    adj,raw,*_=calc(u,c,True)
    low=min(level,second) if second is not None else level
    high=max(level,second) if second is not None else level
    results.append(dict(U_M=u,C_1e18=c,evidence=kind,recipe=recipe,ours_low=low,ours_high=high,
        Baron_adjusted=p,improvement_low=p-high,improvement_high=p-low,
        Baron_D=d,Baron_R=r,Baron_M=m,Baron_actual_C=cost,reference_M=ref,
        Baron_unadjusted_figure9=l,Baron_unadjusted_printed=raw,Baron_adjusted_printed=adj))
for c,tag in [(.5,'C05'),(1,'C10'),(1.5,'C15'),(2,'C20')]:
    win=opt10(tag)
    add(10,c,'observed_dev_selected',win['id'],float(win['val_nll']))
    add(10,c,'observed_frozen','P005',pilot(tag))
for u,key in [(10,'H00'),(20,'H08'),(30,'H12')]:
    f=x[key]
    start=float(f['val_nll'])
    scale=float(next(z['mean_gain'] for z in our['diag'] if z['anchor']==key))/float(
        next(z['mean_gain'] for z in our['diag'] if z['anchor']=='H00'))
    for m in (1,2,3,4):
        steps=200+(int(f['LS'])+m*int(f['LI']))*stride(u*10**6)
        budget=paper_cost(parameters(9),u*10**6,steps)/1e18
        gain=pilot('M1')-pilot('M'+str(m))
        if u==10: assert abs(start-gain-pilot('M'+str(m)))<1e-8
        add(u,budget,'observed' if u==10 or m==1 else 'interval_gain_transfer',f['winner']+' M'+str(m),start-gain,start-gain*scale)
for u,c in [(20,1),(30,1.5)]:
    pick=min([r for r in our['extra'] if int(r['U'])==u*10**6 and int(r['C'])<=c*1e18],key=lambda r:float(r['dev_nll']))
    add(u,c,'observed_partial_grid',pick['id'],float(pick['val_nll']))
for c in (1,2,3):
    oldval,run=alt20(c)
    # Two explicit scenarios: no improvement vs transferring the measured 10M single-run change.
    add(20,c,'legacy_q1_beta_sensitivity',run,oldval,oldval-beta[1]['improvement'])
# U30, 123.57M. Transfer single-run level using either the same U or the same N.
# No further beta or reset bonus. This is a sensitivity analysis, not an uncertainty interval.
for c in (1.5,3):
    f=x['H12']
    r0=200/stride(30_000_000)+int(f['LS'])+int(f['LI'])
    r=c*1e18/(6*parameters(12)*30_000_000)
    within=float(f['val_nll'])+loss(30,12,r)-loss(30,9,r0)
    across=alt20(c/1.5)[0]+loss(30,12,r)-loss(20,12,r)
    add(30,c,'two_anchor_transfer','D12',within,across)
save('paper_forecast.csv',results)
checks=[]
for r in old['paper_u10_c1e18/summary.csv']:
    checks.append((10,int(r['depth']),int(r['base_epochs']),int(r['M']),float(r['validation_nll']),'paper_u10_c1e18'))
checks.append((10,8,128,1,float(old['u10_n50_b128/official_selection/k128/scores.csv'][0]['val_loss']),'D8_single'))
checks.append((20,11,128,1,cp['single128_s0'],'independent_u20'))
audit=[]
for u,d,r,m,v,key in checks:
    q=1 if m==1 and (u,1) in refs else 2
    rd,rr,y=refs[u,q]
    z=loss(u,d,r,m)+y-loss(u,rd,rr,q)
    audit.append(dict(source=key,U_M=u,depth=d,R=r,M=m,observed=v,adjusted=z,error=z-v,
                      C=6*parameters(d)*m*r*u*10**6))
save('paper_checks.csv',audit)
assert all(math.isfinite(r['ours_low']) and r['ours_low']<=r['ours_high'] for r in results)
assert all(0<r['Baron_actual_C']<=round(r['C_1e18']*1e18) for r in results)
for row in results:
    assert row['Baron_actual_C']==6*parameters(row['Baron_D'])*row['U_M']*10**6*row['Baron_R']*row['Baron_M']
assert abs(float(b['val'])-float(a['val'])-cy['comparison.json']['delta'])<1e-12
for a in results:
    print(a['U_M'],round(a['C_1e18'],4),a['recipe'],*[round(a[k],5) for k in ('ours_low','ours_high','Baron_adjusted','improvement_low','improvement_high','Baron_adjusted_printed')])
