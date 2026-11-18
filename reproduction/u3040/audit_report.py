"""CPU-only probability-mixture audits, canonical single targets, and measured optima."""
import csv,hashlib,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
os.environ.setdefault('LAW_U','30000000')
from cim_common import ROOT,PLAN,atomic_json
spec=importlib.util.spec_from_file_location('audit_selector',ROOT/'reproduction/cim_high/cim_select.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
OUT=ROOT/'reproduction/outputs/u3040_law';REPORT=OUT/'report'
def write(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def average(path):
 a=np.memmap(path,dtype=np.float32,mode='r');total=0.
 for start in range(0,len(a),262144):total+=a[start:start+262144].sum(dtype=np.float64)
 return -float(total/len(a))
def main():
 REPORT.mkdir(exist_ok=True);groups=list(csv.DictReader((PLAN/'groups.csv').open()));runs=json.loads((PLAN/'runs.json').read_text());recipes={}
 for r in runs:
  if r['seed']!=0:continue
  folder=OUT/f'U{r["U"]}/runs'/r['run_id'];c=json.loads((folder/'complete.json').read_text());cache=folder/'single_metrics.json'
  if cache.exists():ss=json.loads(cache.read_text())
  else:
   ss=[dict(index=s['index'],epoch=s['epoch'],cal=average(s['calib']['path']),val=average(s['val']['path'])) for s in c['snapshots']];atomic_json(cache,ss)
  best=min(ss,key=lambda x:x['cal']);recipes[(r['U'],r['N'],r['budget_per_trajectory'])]=dict(U=r['U'],N=r['N'],B=r['budget_per_trajectory'],R=r['R'],single_cal=best['cal'],single_val=best['val'],run_id=r['run_id'],selected_epoch=best['epoch'],n_snapshots=len(ss))
  print('CANONICAL_SINGLE',r['U'],r['run_id'],flush=True)
 points=[];configs=[];budget_rows=[]
 for group in groups:
  U,C,M,N,d=[int(group[k]) for k in ['U','C','M','N','depth']];B=int(group['budget_per_trajectory']);folder=OUT/f'U{U}/selection/C{C}_M{M}_d{d}';obj=json.loads((folder/'fitted.json').read_text());ref=recipes[(U,N,B)];candidates=obj['candidates'];seen={};base=dict(U=U,C=C,M=M,N=N,B=B,R=float(group['R_actual']),n_pool=len(candidates))
  def audit(step):
   subset=step['subset'];w=step['weights'];key=hashlib.sha256(json.dumps([[candidates[j]['id'] for j in subset],w]).encode()).hexdigest();p=OUT/f'U{U}/mixture_audits/{key}.json'
   if p.exists():a=json.loads(p.read_text())
   else:
    a={split:old.mixture_audit(candidates,subset,w,split) for split in ['calib','val']};assert abs(a['calib']['nll']-step['calibration_nll'])<1e-8;atomic_json(p,a)
   if key not in seen:
    seen[key]=dict(**base,k=len(subset),validation_nll=a['val']['nll'],calibration_nll=a['calib']['nll'],audit_path=str(p),single_val=ref['single_val'],single_cal=ref['single_cal'])
   return seen[key]
  for r in obj['extra_k_points']:audit(r)
  for r in obj['results']:
   if not r['feasible']:
    budget_rows.append(dict(**base,I=r['I'],feasible=False,k=0,calibration_nll='',validation_nll='',actual_inference_flops=0));continue
   a=audit(r);budget_rows.append(dict(**base,I=r['I'],feasible=True,k=a['k'],calibration_nll=a['calibration_nll'],validation_nll=a['validation_nll'],actual_inference_flops=r['actual_inference_flops']))
  pool1=next(a for a in seen.values() if a['k']==1);sel=ref['single_val']-pool1['validation_nll']
  configs.append(dict(**base,single_cal=ref['single_cal'],single_val=ref['single_val'],pool1_cal=pool1['calibration_nll'],pool1_val=pool1['validation_nll'],selection_cal_gain=ref['single_cal']-pool1['calibration_nll'],selection_val_gain=sel))
  for a in seen.values():points.append(dict(**a,pool1_val=pool1['validation_nll'],pool1_cal=pool1['calibration_nll'],selection_gain=sel,averaging_gain=pool1['validation_nll']-a['validation_nll']))
  atomic_json(folder/'complete.json',dict(audited=True,U=U,C=C,M=M,N=N,budget_results=[r for r in budget_rows if r['U']==U and r['C']==C and r['M']==M and r['N']==N]));print('AUDITED_GROUP',U,C,M,N,flush=True)
 write(REPORT/'comparison.csv',budget_rows);write(REPORT/'new_validation_points.csv',points);write(REPORT/'new_configurations.csv',configs);write(REPORT/'new_single_seed0_recipes.csv',list(recipes.values()))
 opt=[]
 for key in sorted(set((r['U'],r['C'],r['I']) for r in budget_rows)):
  eligible=[r for r in budget_rows if (r['U'],r['C'],r['I'])==key and r['feasible']];best=min(eligible,key=lambda r:r['calibration_nll']);oracle=min(eligible,key=lambda r:r['validation_nll']);opt.append(dict(**best,validation_oracle_N=oracle['N'],validation_oracle_M=oracle['M'],validation_oracle_loss=oracle['validation_nll'],calibration_selection_regret=best['validation_nll']-oracle['validation_nll'],tested_pairs=len(eligible)))
 write(REPORT/'optima.csv',opt)
 # Add old U20M as a third controlled U level. Preserve all old source files.
 for name,new in [('validation_points',points),('configurations',configs),('single_seed0_recipes',list(recipes.values()))]:
  prev=list(csv.DictReader((ROOT/f'reproduction/outputs/separate_ensemble_law/{name}.csv').open()));combined=[]
  for a in prev:
   b=dict(U=20000000,**a)
   for k in ['U','C','M','N','B','k','n_pool']:
    if k in b:b[k]=int(b[k])
   for k in ['R','validation_nll','calibration_nll','single_val','single_cal','pool1_val','pool1_cal','selection_gain','averaging_gain','selection_val_gain','selection_cal_gain']:
    if k in b:b[k]=float(b[k])
   combined.append(b)
  common=[k for k in new[0] if k in combined[0]];write(REPORT/f'{name}.csv',[{k:a[k] for k in common} for a in combined+new])
 atomic_json(REPORT/'audit_summary.json',dict(new_groups=len(configs),new_unique_mixtures=len(points),canonical_new_recipes=len(recipes),optima=len(opt),selection='calibration only; validation oracle diagnostic separately labelled',notes=['Nested U datasets share tokens and held-out sets; leave-U-out is not an independent-corpus test.','Configuration grid is deliberately sparse and differs by C; optimal refers to tested pairs only.','No repeated seed bundles; trajectory seeds 0/1/2 are ensemble members, not full experimental replicates.']))
 plot(opt,budget_rows)
def plot(opt,rows):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,4,figsize=(16,7),sharex=True)
 for i,U in enumerate([30000000,40000000]):
  for j,C in enumerate([2*10**17,4*10**17,8*10**17,16*10**17]):
   ax=axes[i,j]
   for M in [1,2,3]:
    vals=[]
    for I in sorted(set(r['I'] for r in opt)):
     e=[r for r in rows if r['U']==U and r['C']==C and r['M']==M and r['I']==I and r['feasible']]
     if e:vals.append(min(e,key=lambda r:r['calibration_nll']))
    ax.plot([r['I']/1e9 for r in vals],[r['validation_nll'] for r in vals],marker='o',label=f'M={M}')
   for r in opt:
    if r['U']==U and r['C']==C:ax.annotate(f'{r["N"]/1e6:.0f}/{r["M"]}/{r["k"]}',(r['I']/1e9,r['validation_nll']),fontsize=7,xytext=(0,-13),textcoords='offset points')
   ax.set_xscale('log',base=2);ax.set_title(f'U={U/1e6:.0f}M, C={C:.1e}');ax.set_xlabel('Inference GFLOPs/token');ax.set_ylabel('Validation NLL');ax.legend(fontsize=8)
 fig.suptitle('Calibration-selected results; labels = N(M params) / M / k');fig.tight_layout();fig.savefig(REPORT/'selection_comparison.png',dpi=180);fig.savefig(REPORT/'selection_comparison.pdf');plt.close(fig)
if __name__=='__main__':main()
