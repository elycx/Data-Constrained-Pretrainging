"""Separate single-snapshot learning and ensemble gain before extending a loss law."""
import csv,json,math,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fit_paper_snapshot_law import ROOT,load_rows,inputs,evaluate,NAMES
OUT=ROOT/'reproduction/outputs/law_diagnostics'
def dump_csv(path,rows):
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 OUT.mkdir(exist_ok=True);_,rows=load_rows();old=json.loads((ROOT/'reproduction/outputs/paper_snapshot_law/summary.json').read_text());model=old['models'][old['selected_model']];spec=model['specification'];folds={r['held_group']:r for r in model['cv']['C']['folds']}
 single={};depth={}
 for exp in ['u20_cim_fine','u20_cim_high']:
  for r in csv.DictReader((ROOT/f'reproduction/outputs/{exp}/report/snapshot_single_NLL.csv').open()):
   key=(r['run_id'],round(float(r['epoch']),8));val=(float(r['calib_nll']),float(r['val_nll']))
   if key in single:assert max(abs(a-b) for a,b in zip(single[key],val))<1e-8
   single[key]=val
  for r in csv.DictReader((ROOT/f'reproduction/plans/{exp}/models.csv').open()):depth[int(r['N_paper'])]=int(r['depth'])
 baselines={};enriched=[]
 for r in rows:
  cfg=(r['C'],r['M'],r['N'])
  if cfg not in baselines:
   exp=r['experiment'];p=ROOT/f'reproduction/outputs/{exp}/selection/C{r["C"]}_M{r["M"]}_d{depth[r["N"]]}/matched_greedy_path.json';obj=json.loads(p.read_text());candidate=obj['candidates'][obj['path'][0]['subset'][0]]
   cal,val=single[(candidate['run_id'],round(candidate['epoch'],8))];assert abs(cal-obj['path'][0]['loss'])<1e-8
   baselines[cfg]=dict(C=r['C'],M=r['M'],N=r['N'],R=r['R'],B=r['C']//r['M'],baseline_cal=cal,baseline_val=val,selected_run=candidate['run_id'],selected_epoch=candidate['epoch'],n_pool=r['n_pool'],path=str(p))
  base=baselines[cfg];members=json.loads(r['members']);weights=np.array([v['weight'] for v in members]);assert abs(weights.sum()-1)<1e-8
  mass={}
  for v in members:mass[v['seed']]=mass.get(v['seed'],0)+v['weight']
  kval=1/float(weights@weights);mval=1/sum(v*v for v in mass.values());avg_epoch=sum(v['weight']*v['epoch'] for v in members);meanloss=sum(v['weight']*single[(v['run_id'],round(v['epoch'],8))][1] for v in members)
  xx=inputs([r]);p=np.array([folds[r['C']]['parameters'][n] for n in NAMES]);pred=float(evaluate(xx,p,spec)[0]);xx[:,3]=1;predbase=float(evaluate(xx,p,spec)[0]);gain=base['baseline_val']-r['validation_nll'];gainerror=(predbase-pred)-gain;baseerror=predbase-base['baseline_val'];assert abs(baseerror-gainerror-(pred-r['validation_nll']))<1e-10
  assert meanloss-r['validation_nll']>=-1e-8
  enriched.append(dict(C=r['C'],M=r['M'],N=r['N'],k=r['k'],R=r['R'],B=r['C']//r['M'],n_pool=r['n_pool'],validation_nll=r['validation_nll'],calibration_nll=r['calibration_nll'],effective_k=kval,effective_M=mval,M_used=len(mass),weighted_epoch=avg_epoch,epoch_fraction=avg_epoch/r['R'],weighted_member_loss=meanloss,jensen_gain=meanloss-r['validation_nll'],baseline_single_val=base['baseline_val'],ensemble_gain=gain,old_C_cv_prediction=pred,old_C_cv_base_prediction=predbase,base_error=baseerror,gain_error=gainerror,total_error=pred-r['validation_nll'],audit_path=r['audit_path']))
 baselist=list(baselines.values());dump_csv(OUT/'enriched_points.csv',enriched);dump_csv(OUT/'single_baselines.csv',baselist)
 colors={1:'#2878b5',2:'#e77b20',4:'#369446'}
 fig,axes=plt.subplots(1,3,figsize=(16,4.6))
 for M,col in colors.items():
  b=[r for r in baselist if r['M']==M];axes[0].scatter([r['R'] for r in b],[r['baseline_val'] for r in b],label=f'M={M}',color=col)
  a=[r for r in enriched if r['M']==M]
  for ax,key in zip(axes[1:],['base_error','gain_error']):ax.scatter([r['R'] for r in a],[r[key] for r in a],s=18,color=col,label=f'M={M}',alpha=.7)
 for ax,title,ylabel in zip(axes,['Best single snapshot, chosen by calibration','Leave-C-out baseline error','Leave-C-out ensemble-gain error'],['Single validation NLL','Predicted L1 - observed L1','Predicted gain - observed gain']):
  ax.set(xscale='log',xlabel='Actual epochs R',ylabel=ylabel,title=title);ax.grid(alpha=.2)
 for ax in axes[1:]:ax.axhline(0,color='black',linestyle='--',lw=1)
 axes[0].legend();fig.tight_layout();fig.savefig(OUT/'error_decomposition.png',dpi=170);fig.savefig(OUT/'error_decomposition.pdf');plt.close(fig)
 # Learning curves without the k confound, same N across recipes.
 Ns=sorted(set(r['N'] for r in baselist));fig,axes=plt.subplots(2,4,figsize=(16,8))
 fullp=np.array([model['parameters'][n] for n in NAMES])
 for ax,N in zip(axes.flat,Ns):
  g=[r for r in baselist if r['N']==N]
  for M,col in colors.items():
   a=sorted([r for r in g if r['M']==M],key=lambda r:r['R']);ax.scatter([r['R'] for r in a],[r['baseline_val'] for r in a],color=col,marker={1:'o',2:'s',4:'^'}[M],label=f'M={M}')
  rr=np.geomspace(min(v['R'] for v in g),max(v['R'] for v in g),100);xx=np.column_stack([np.full(100,N/3e7),rr/16,np.ones(100),np.ones(100),np.ones(100),np.ones(100)])
  ax.plot(rr,evaluate(xx,fullp,spec),'k--',label='Old fitted L1');ax.set(xscale='log',xlabel='Actual epochs R',ylabel='Best-single validation NLL',title=f'N={N/1e6:.1f}M');ax.grid(alpha=.2)
 axes.flat[-1].axis('off');axes.flat[0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'single_learning_curves.png',dpi=170);fig.savefig(OUT/'single_learning_curves.pdf');plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(15,4.5))
 for M,col in colors.items():
  a=[r for r in enriched if r['M']==M];axes[0].scatter([r['k'] for r in a],[r['effective_k'] for r in a],s=17,color=col,label=f'M={M}',alpha=.7);axes[1].scatter([r['effective_k']/r['k'] for r in a],[r['gain_error'] for r in a],s=17,color=col,alpha=.7);axes[2].scatter([r['effective_M']/r['M'] for r in a],[r['gain_error'] for r in a],s=17,color=col,alpha=.7)
 axes[0].plot([1,50],[1,50],'k--');axes[0].set(xlabel='Count k',ylabel='Effective count 1 / sum(w^2)',title='Weights make count k imperfect');axes[0].legend()
 axes[1].set(xlabel='Effective k / count k',ylabel='Predicted gain - observed gain',title='Gain residual vs weight concentration');axes[2].set(xlabel='Effective trajectories / trained M',ylabel='Predicted gain - observed gain',title='Gain residual vs seed concentration')
 for ax in axes:ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(OUT/'effective_members.png',dpi=170);fig.savefig(OUT/'effective_members.pdf');plt.close(fig)
 # Controlled differences at the same N, per-trajectory training budget, k.
 lookup={(r['B'],r['N'],r['M'],r['k']):r for r in enriched};pairs=[]
 for r in enriched:
  if r['M']==1:continue
  a=lookup.get((r['B'],r['N'],1,r['k']))
  if a:pairs.append(dict(B=r['B'],N=r['N'],R=r['R'],k=r['k'],M=r['M'],validation_gain_M1_minus_M=a['validation_nll']-r['validation_nll']))
 if pairs:dump_csv(OUT/'matched_recipe_M_gains.csv',pairs)
 summary={'slurm_job':os.getenv('SLURM_JOB_ID'),'points':len(rows),'single_baselines':len(baselist),'base_C_cv_RMSE':float(np.sqrt(np.mean([r['base_error']**2 for r in enriched]))),'gain_C_cv_RMSE':float(np.sqrt(np.mean([r['gain_error']**2 for r in enriched]))),'total_C_cv_RMSE':float(np.sqrt(np.mean([r['total_error']**2 for r in enriched]))),'base_gain_error_correlation':float(np.corrcoef([r['base_error'] for r in enriched],[r['gain_error'] for r in enriched])[0,1]),'k_effective_over_k_median':float(np.median([r['effective_k']/r['k'] for r in enriched])),'M_not_all_used_points':sum(r['M_used']<r['M'] for r in enriched),'M_effective_over_M_median':float(np.median([r['effective_M']/r['M'] for r in enriched])),'M_controlled_pairs':len(pairs),'B_unique':sorted(set(r['B'] for r in enriched)),'caveats':['Best single baseline is selected using calibration, then evaluated on validation.','Effective counts and selected ages use fitted weights; diagnostic oracles, unavailable from C/M/k/N alone.','Identical per-trajectory budgets B=C/M can share training trajectories across C splits. Leave-B-out prevents that recipe reuse.','Total error = baseline error - gain error; components are correlated, not causal variance attribution.']}
 (OUT/'diagnostics.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
