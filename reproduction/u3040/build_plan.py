"""Freeze budgeted U30/40M follow-up; standard-library only on login node."""
import csv,json,math,glob,statistics,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];PLAN=ROOT/'reproduction/plans/u3040_law';OUT=ROOT/'reproduction/outputs/u3040_law'
def write(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def schedule(q,E):
 half=q//2;ends=list(range(half+E,q,E))+[q];batches=[];start=0
 for stop in [half]+ends:
  while start<stop:end=min(start+240,stop);batches.append((start,end));start=end
 return half,ends,batches
models={}
for name in ['u20_cim_fine','u20_cim_high']:
 for row in csv.DictReader((ROOT/f'reproduction/plans/{name}/models.csv').open()):models[int(row['depth'])]=row
write(PLAN/'models.csv',[models[d] for d in [7,8,9,11]])
choices={2:[(7,1),(9,1),(7,2),(8,2),(7,3)],4:[(8,1),(9,1),(7,2),(9,2),(8,3)],8:[(9,1),(11,1),(8,2),(9,2),(9,3)],16:[(9,1),(11,1),(9,2),(11,2),(8,3)]}
rates={d:[] for d in models}
for name in ['u20_cim_fine','u20_cim_high']:
 for p in (ROOT/f'reproduction/outputs/{name}/runs').glob('*/complete.json'):
  x=json.loads(p.read_text());r=x['identity']['run'];B=int(r['budget_per_trajectory'])
  if B>=10**17:rates[int(r['depth'])].append(x['elapsed_seconds']/3600/(B/1e18))
groups=[];runs={}
for U in [30_000_000,40_000_000]:
 E=math.ceil(U/2048);tail=U-(E-1)*2048
 for c,pairs in choices.items():
  C=c*10**17
  for d,M in pairs:
   model=models[d];N=int(model['N_paper']);f=int(model['train_flops_per_padded_token']);B=C//M
   q=B//(f*2048);actual=M*q*2048*f
   def tokens(q):return q//E*U+(q%E)*2048
   R=tokens(q)/U;half,ends,batches=schedule(q,E);sn=len(ends)
   # Same matched-pool definition as previous scans, with full-budget single-run schedule.
   primary=len(schedule(C//(f*2048),E)[1]);assert primary<=M*sn and primary>=M and R>=1
   g=dict(U=U,C=C,M=M,depth=d,N=N,budget_per_trajectory=B,R_actual=R,sequence_rows_per_trajectory=q,target_tokens_per_trajectory=tokens(q),updates_per_trajectory=len(batches),snapshots_per_trajectory=sn,native_candidates=M*sn,primary_candidates=primary,feasible='True',actual_train_flops=actual)
   groups.append(g)
   for seed in range(M):
    key=(U,d,B,seed);rid=f'd{d}_B{B}_s{seed}'
    if key not in runs:runs[key]=dict(U=U,run_id=rid,depth=d,N=N,budget_per_trajectory=B,seed=seed,sequence_rows=q,R=R,updates=len(batches),snapshots=sn,reuse_for=[],estimate_gpu_hours=B/1e18*statistics.median(rates[d]),conservative_gpu_hours=B/1e18*max(rates[d]))
    runs[key]['reuse_for'].append(f'C{C}_M{M}')
runs=list(runs.values());runs.sort(key=lambda r:(r['U'],r['budget_per_trajectory'],r['depth'],r['seed']))
for i,r in enumerate(runs):r['index']=i;r['reuse_for']=';'.join(r['reuse_for'])
write(PLAN/'groups.csv',groups);write(PLAN/'trajectory_reuse.csv',runs)
(PLAN/'runs.json').write_text(json.dumps(runs,indent=2)+'\n')
for U in [30_000_000,40_000_000]:
 p=OUT/f'U{U}';p.mkdir(exist_ok=True)
 write(p/'groups.csv',[g for g in groups if g['U']==U]);write(p/'trajectory_reuse.csv',[r for r in runs if r['U']==U])
est=dict(groups=len(groups),unique_trajectories=len(runs),canonical_training_flops=sum(r['budget_per_trajectory'] for r in runs),training_gpu_hours=sum(r['estimate_gpu_hours'] for r in runs),conservative_training_gpu_hours=sum(r['conservative_gpu_hours'] for r in runs),selection_and_gate_allowance_gpu_hours=3,total_expected_range=[42,48],authorization_gpu_hours=50,inference_budgets=[150000000,300000000,600000000,1200000000,2400000000,4800000000],rationale=['Five pairs per U/C, identical grids across U for controlled U comparisons.','M1 spans larger models, M2 includes smaller neighbours, M3 explicitly tests independent-trajectory extrapolation.','Reuse requires identical U,N,B,seed and full recipe; no prefix or checkpoint approximation.','Old law U exponent is unidentifiable; it is a heuristic, not an asserted U30/40 prediction.','Matched weighted greedy primary, choose N/M by calibration; validation reports performance.','Maximum inference scan uses real decode costs, budget cap, saved candidate pool.'],cost_method='Historical completed H100 runs including compile, validation, checkpoints; median and max elapsed/B by architecture. U increase reduces snapshot frequency, but no assumed speedup.' )
(PLAN/'estimate.json').write_text(json.dumps(est,indent=2)+'\n');print(json.dumps(est,indent=2))
