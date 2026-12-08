"""Canonical M=k=1 reference and dense observed greedy k curves from existing caches."""
import csv,json,hashlib,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fit_paper_snapshot_law import ROOT,load_rows,write_csv
OUT=ROOT/'reproduction/outputs/separate_ensemble_law'
def main():
 OUT.mkdir(exist_ok=True);_,primary=load_rows();singles={};depth={}
 for exp in ['u20_cim_fine','u20_cim_high']:
  for r in csv.DictReader((ROOT/f'reproduction/outputs/{exp}/report/snapshot_single_NLL.csv').open()):
   key=(r['run_id'],round(float(r['epoch']),8));v=(float(r['calib_nll']),float(r['val_nll']))
   if key in singles:assert max(abs(a-b) for a,b in zip(v,singles[key]))<1e-8
   singles[key]=v
  for r in csv.DictReader((ROOT/f'reproduction/plans/{exp}/models.csv').open()):depth[int(r['N_paper'])]=int(r['depth'])
 recipes={};configs={};dense=[];manifest=[]
 for r in primary:
  C,M,N=r['C'],r['M'],r['N'];B=C//M;recipe=(N,B);cfg=(C,M,N)
  if recipe not in recipes:
   run=f'd{depth[N]}_B{B}_s0';available=[(epoch,cal,val) for (rid,epoch),(cal,val) in singles.items() if rid==run];assert available,run;epoch,cal,val=min(available,key=lambda v:v[1]);recipes[recipe]=dict(N=N,B=B,R=r['R'],single_cal=cal,single_val=val,run_id=run,selected_epoch=epoch,n_snapshots=len(available))
  assert abs(recipes[recipe]['R']-r['R'])<1e-6
  if cfg in configs:continue
  exp=r['experiment'];paths=[]
  dirs=['selection','selection_i015','selection_i030'] if exp=='u20_cim_fine' else ['selection','selection_extra_i']
  for folder in dirs:
   p=ROOT/f'reproduction/outputs/{exp}/{folder}/C{C}_M{M}_d{depth[N]}/matched_greedy_path.json'
   if p.exists():paths.append((p,json.loads(p.read_text())))
  path,obj=max(paths,key=lambda v:len(v[1]['path']));ids=[a['id'] for a in obj['candidates']]
  for pp,oo in paths:
   assert ids==[a['id'] for a in oo['candidates']]
   for a,b in zip(oo['path'],obj['path']):assert abs(a['loss']-b['loss'])<1e-9
  first=obj['candidates'][obj['path'][0]['subset'][0]];cal,val=singles[(first['run_id'],round(first['epoch'],8))];reference=recipes[recipe]
  if M==1:assert abs(reference['single_cal']-cal)<1e-8 and abs(reference['single_val']-val)<1e-8
  configs[cfg]=dict(C=C,M=M,N=N,B=B,R=r['R'],n_pool=len(ids),single_cal=reference['single_cal'],single_val=reference['single_val'],pool1_cal=cal,pool1_val=val,selection_cal_gain=reference['single_cal']-cal,selection_val_gain=reference['single_val']-val,path=str(path))
  manifest.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
  for j,step in enumerate(obj['path']):
   keep=[(idx,w) for idx,w in zip(step['subset'],step['weights']) if w>0];mass={}
   for idx,w in keep:
    seed=obj['candidates'][idx]['seed'];mass[seed]=mass.get(seed,0)+w
   dense.append(dict(C=C,M=M,N=N,B=B,R=r['R'],requested_k=j+1,k=len(keep),M_used=len(mass),effective_k=1/sum(w*w for _,w in keep),effective_M=1/sum(w*w for w in mass.values()),calibration_nll=step['loss'],pool1_cal=cal,calibration_gain=cal-step['loss'],seed0_reference_gain=reference['single_cal']-step['loss']))
 points=[]
 for r in primary:
  c=configs[(r['C'],r['M'],r['N'])];points.append({k:r[k] for k in ['C','M','N','k','R','n_pool','validation_nll','calibration_nll','audit_path']}|dict(B=c['B'],single_val=c['single_val'],single_cal=c['single_cal'],pool1_val=c['pool1_val'],pool1_cal=c['pool1_cal'],selection_gain=c['selection_val_gain'],averaging_gain=c['pool1_val']-r['validation_nll']))
 write_csv(OUT/'single_seed0_recipes.csv',list(recipes.values()));write_csv(OUT/'configurations.csv',list(configs.values()));write_csv(OUT/'dense_k_calibration.csv',dense);write_csv(OUT/'validation_points.csv',points)
 # Complete fixed-M panels: same C/M/N curve holds its actual R fixed while k changes.
 Ns=sorted(depth);Cs=sorted(set(r['C'] for r in primary));palette={n:plt.cm.tab10(j) for j,n in enumerate(Ns)};fig,axes=plt.subplots(3,5,figsize=(23,12))
 for ri,M in enumerate([1,2,4]):
  for ci,C in enumerate(Cs):
   ax=axes[ri,ci];rr=[r for r in dense if r['C']==C and r['M']==M]
   if not rr:ax.text(.5,.5,'Not measured',ha='center',va='center',transform=ax.transAxes);ax.axis('off');continue
   for N in sorted(set(r['N'] for r in rr)):
    a=sorted([r for r in rr if r['N']==N],key=lambda r:r['requested_k']);ax.plot([r['k'] for r in a],[r['calibration_gain'] for r in a],color=palette[N],lw=1.3)
   ax.axvline(M,color='gray',linestyle=':',alpha=.65);ax.set(title=f'C={C:.0e}, M={M}',xlabel='Actual positive-weight k',ylabel='Calibration gain from pooled best single');ax.grid(alpha=.2)
 handles=[plt.Line2D([0],[0],color=palette[n],label=f'N={n/1e6:.1f}M') for n in Ns];fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.975),ncol=7);fig.suptitle('Fixed N,R,M curves: dense observed greedy paths; dotted k=M',y=.995);fig.tight_layout(rect=(0,0,1,.94));fig.savefig(OUT/'fixed_M_k_observed.png',dpi=150);fig.savefig(OUT/'fixed_M_k_observed.pdf');plt.close(fig)
 total=0;covered=0;nonmonotonic=0
 for cfg,c in configs.items():
  a=[r for r in dense if (r['C'],r['M'],r['N'])==cfg]
  eligible=[r for r in a if r['requested_k']==c['M']]
  if c['M']>1 and eligible:total+=1;covered+=eligible[0]['M_used']==c['M']
  nonmonotonic+=sum(b['calibration_nll']>a0['calibration_nll']+1e-8 for a0,b in zip(a,a[1:]))
 summary={'slurm_job':os.getenv('SLURM_JOB_ID'),'canonical_single_recipes':len(recipes),'configurations':len(configs),'validation_points':len(points),'dense_calibration_points':len(dense),'all_seeds_covered_at_requested_k_M':{'covered':covered,'eligible':total},'cal_loss_increases_along_requested_k':nonmonotonic,'negative_selection_cal_gain_configs':sum(c['selection_cal_gain']< -1e-8 for c in configs.values()),'selection_val_gain_range':[min(c['selection_val_gain'] for c in configs.values()),max(c['selection_val_gain'] for c in configs.values())],'manifests':manifest,'notes':['Single baseline is best calibration-selected snapshot from seed0 alone at each N and per-trajectory budget B.','Canonical seed0 uses all native snapshots; pooled matched selection can thin candidates.','Dense curves are calibration losses of weights fitted on calibration, not independent validation.','k is actual positive-weight count; requested_k is the greedy path size before pruning zero weights.','M=1 pooled best-single loss equals the canonical reference; M>1,k=1 selection may have positive or negative validation gain.']}
 (OUT/'prepared.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='manifests'},indent=2),flush=True)
if __name__=='__main__':main()
