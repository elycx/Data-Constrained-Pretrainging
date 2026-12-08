"""Compare paper-skeleton extensions on identical rows/splits and record limitations."""
import csv,json,hashlib,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fit_paper_snapshot_law import ROOT,SRC,OUT,NAMES,SPECS,load_rows,inputs,evaluate,metrics,fit,write_csv
SELECTED='paper_k_gated_huber_reduced'
def huber_score(y,p,C):
 C=np.asarray(C,dtype=np.float64)
 if np.any(p<=0):return None
 z=np.abs(np.log(p)-np.log(y));d=.001;h=np.where(z<=d,.5*z*z,d*(z-.5*d));return float(np.sum(C*h)/np.sum(C))
def main():
 raw,rows=load_rows();x=inputs(rows);y=np.array([r['validation_nll'] for r in rows]);C=np.array([r['C'] for r in rows]);models={};predictions=[];runs={}
 for name in SPECS:
  p=OUT/f'run_{name}.json';assert p.exists(),p;r=json.loads(p.read_text());runs[name]=r;models.update(r['models']);assert r['unique_primary_points']==len(rows)
  predictions+=list(csv.DictReader((OUT/f'cv_predictions_{name}.csv').open()))
 # Comparator predictions are already out-of-fold and use the identical configuration split.
 prior=ROOT/'reproduction/outputs/loss_cmkn_fit';prior_report=json.loads((prior/'fit_results.json').read_text())
 for r in csv.DictReader((prior/'cv_predictions.csv').open()):
  if r['model'] in ['log_quadratic','power']:predictions.append(dict(r,model='previous_'+r['model']))
 for r in predictions:
  for k in ['C','M','N','k']:r[k]=int(r[k])
  for k in ['actual','predicted']:r[k]=float(r[k])
 comparison=[]
 for name in list(models)+['previous_log_quadratic','previous_power']:
  if name.startswith('previous_'):
   v=prior_report['models'][name.removeprefix('previous_')];npar=len(v['coefficients']);row=dict(model=name,n_parameters=npar,objective='nll',train_RMSE=v['train']['RMSE'],train_R2=v['train']['R2'])
  else:
   v=models[name];row=dict(model=name,n_parameters=len(v['diagnostics']['free_parameters']),objective=v['specification']['objective'],train_RMSE=v['train']['RMSE'],train_R2=v['train']['R2'])
  for split in ['C','N','config5']:
   ps=[r for r in predictions if r['model']==name and r['split']==split];assert len(ps)==len(rows)
   yy=np.array([r['actual'] for r in ps]);pp=np.array([r['predicted'] for r in ps]);cc=np.array([r['C'] for r in ps]);row[f'{split}_CV_RMSE']=metrics(yy,pp)['RMSE'];row[f'{split}_CV_weighted_log_Huber']=huber_score(yy,pp,cc)
  comparison.append(row)
 write_csv(OUT/'model_comparison.csv',comparison);write_csv(OUT/'cv_predictions.csv',predictions)
 # Rank N only at measured k choices, not at invented counterfactual ensembles.
 group={}
 for r in raw:
  if r['pool']=='matched' and r['method']=='weighted_greedy':group.setdefault((r['C'],r['M'],r['I']),[]).append(r)
 rankings={};rank_rows=[]
 for name in [v['model'] for v in comparison]:
  lookup={(r['C'],r['M'],r['N'],r['k']):r['predicted'] for r in predictions if r['model']==name and r['split']=='C'}
  details=[]
  for (c,m,i),rs in sorted(group.items()):
   actual=min(rs,key=lambda r:r['validation_nll']);estimated=min(rs,key=lambda r:lookup[(r['C'],r['M'],r['N'],r['k'])]);details.append(dict(model=name,C=c,M=m,I=i,actual_N=actual['N'],predicted_N=estimated['N'],N_match=actual['N']==estimated['N'],validation_regret=estimated['validation_nll']-actual['validation_nll']))
  rank_rows+=details;rankings[name]={'N_matches':sum(r['N_match'] for r in details),'total':len(details),'mean_validation_regret':float(np.mean([r['validation_regret'] for r in details])),'max_validation_regret':max(r['validation_regret'] for r in details)}
 write_csv(OUT/'N_ranking.csv',rank_rows)
 selected=models[SELECTED];p=np.array([selected['parameters'][n] for n in NAMES]);spec=selected['specification'];components=evaluate(x,p,spec,components=True)
 write_csv(OUT/'components.csv',[dict(C=r['C'],M=r['M'],N=r['N'],k=r['k'],R=r['R'],observed=r['validation_nll'],**{n:float(v[j]) for n,v in components.items()}) for j,r in enumerate(rows)])
 # Sensitivity to equal total configuration weight and to target/policy.
 counts={}
 for r in rows:counts[(r['C'],r['M'],r['N'])]=counts.get((r['C'],r['M'],r['N']),0)+1
 cw=np.array([1/counts[(r['C'],r['M'],r['N'])] for r in rows]);cw/=cw.mean()
 sensitivity={}
 for label,rr,target,weights in [('equal_configuration_weight',rows,'validation_nll',cw),('calibration_target',rows,'calibration_nll',None),('native_pool',load_rows('native','weighted_greedy')[1],'validation_nll',None),('paper_selection',load_rows('matched','paper_converged')[1],'validation_nll',None)]:
  xx=inputs(rr);yy=np.array([r[target] for r in rr]);pp,dd=fit(xx,yy,spec,starts=12,w_override=weights)
  sensitivity[label]={'n':len(rr),'parameters':dict(zip(NAMES,map(float,pp))),'train':metrics(yy,evaluate(xx,pp,spec)),'diagnostics':dd}
 # Shape checks at fixed training allocation: more allowed snapshots cannot worsen this surrogate.
 ks=np.arange(1,51,dtype=float);max_increase=-np.inf;mingain=np.inf;minloss=np.inf
 for xx in x:
  batch=np.repeat(xx[None,:],len(ks),axis=0);batch[:,3]=ks;pred=evaluate(batch,p,spec);max_increase=max(max_increase,float(np.diff(pred).max()));minloss=min(minloss,float(pred.min()))
  at1=batch[:1].copy();at1[:,3]=1;gain=evaluate(at1,p,spec,components=True)['deep_gain'];assert abs(gain[0])<1e-12
  atm1=batch.copy();atm1[:,2]=1;assert np.max(np.abs(evaluate(atm1,p,spec,components=True)['deep_gain']))<1e-12
 assert max_increase<=1e-10
 # Known architecture cost makes R a derived quantity from C/M/N. Interpolation is a recipe approximation.
 costs={}
 for exp in ['u20_cim_fine','u20_cim_high']:
  for r in csv.DictReader((ROOT/f'reproduction/plans/{exp}/models.csv').open()):costs[int(r['N_paper'])]=int(r['train_flops_per_padded_token'])
 Rapprox=np.array([r['C']/(r['M']*20e6*costs[r['N']]) for r in rows]);Ractual=np.array([r['R'] for r in rows]);Rerror=float(np.max(np.abs(Rapprox-Ractual)/Ractual))
 # Out-of-fold prediction comparison.
 names=['previous_log_quadratic','paper_no_k_huber','paper_k_huber','paper_k_capped_huber_wide','paper_k_capped_huber_reduced',SELECTED]
 fig,axes=plt.subplots(2,3,figsize=(13,8))
 for ax,name in zip(axes.flat,names):
  rr=[r for r in predictions if r['model']==name and r['split']=='C'];a=np.array([r['actual'] for r in rr]);b=np.array([r['predicted'] for r in rr]);ax.scatter(a,b,c=np.log10([r['C'] for r in rr]),s=13,cmap='viridis');lo=min(a.min(),b.min());hi=max(a.max(),b.max());ax.plot([lo,hi],[lo,hi],'k--');rmse=np.sqrt(np.mean((a-b)**2));ax.set(title=f'{name}\nLeave-C-out RMSE={rmse:.4f}',xlabel='Observed validation NLL',ylabel='Held-out prediction')
 fig.tight_layout();fig.savefig(OUT/'model_comparison.png',dpi=180);fig.savefig(OUT/'model_comparison.pdf');plt.close(fig)
 # Conditional k curves, within each configuration's observed k range.
 configs=[(5*10**16,1,29933568),(10**17,2,22241280),(2*10**17,4,22241280),(4*10**17,2,64806912),(8*10**17,1,100835328),(8*10**17,2,64806912)]
 fig,axes=plt.subplots(2,3,figsize=(13,7))
 for ax,(c,m,n) in zip(axes.flat,configs):
  rr=sorted([r for r in rows if r['C']==c and r['M']==m and r['N']==n],key=lambda r:r['k']);xx=inputs(rr);kk=np.geomspace(min(r['k'] for r in rr),max(r['k'] for r in rr),100);batch=np.repeat(xx[:1],len(kk),axis=0);batch[:,3]=kk
  ax.plot(kk,evaluate(batch,p,spec),label='Paper-based fitted law');ax.scatter([r['k'] for r in rr],[r['validation_nll'] for r in rr],color='#e77b20',label='Observed policy-selected mixtures');ax.set(xlabel='k',ylabel='Validation NLL',title=f'C={c:.0e}, M={m}, N={n/1e6:.1f}M');ax.grid(alpha=.2)
 axes[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(OUT/'loss_vs_k.png',dpi=180);fig.savefig(OUT/'loss_vs_k.pdf');plt.close(fig)
 # Approximate C->R mapping test on all input records.
 approximate_x=x.copy();approximate_x[:,1]=Rapprox/16;R_prediction_error=float(np.max(np.abs(evaluate(approximate_x,p,spec)-evaluate(x,p,spec))))
 summary={'slurm_job':os.getenv('SLURM_JOB_ID'),'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),'models':models,'run_metadata':{n:{k:v for k,v in r.items() if k!='models'} for n,r in runs.items()},'selected_model':SELECTED,'selected_parameters':selected['parameters'],'comparison':comparison,'ranking':rankings,'sensitivity':sensitivity,'shape_checks':{'maximum_loss_increase_per_added_snapshot':max_increase,'minimum_predicted_loss_on_observed_configurations_k1_to_50':minloss,'deep_gain_zero_at_M1_and_k1':True},'architecture_train_flops_per_padded_token':costs,'C_to_R_approximation':{'definition':'R=C/(M*20M*architecture_train_flops_per_padded_token(N))','max_relative_R_error':Rerror,'max_prediction_change':R_prediction_error},'caveats':['Selected profile is exploratory after comparing several models, not nested-CV-certified.','Single trained seed bundle; config CV can share trajectories.','U held fixed: data exponents cannot be identified.','Full overfitting term is weakly identified; reduced selected model fixes its amplitude to zero. This is not evidence that real overfitting is absent.','k and M differ; k=1 gain gate excludes averaging gain but cannot represent best-of-M selection advantage.','Weights/member identities/correlations omitted; k counts positive-weight members, not effective sample size.','Predicting I allocations by plugging in kmax would extrapolate to unmeasured mixtures; grid-ranking diagnostic uses observed selected k.','Cross-validation treats validation loss as exploratory regression response; no new independent test.','Coordinate ranges do not guarantee feasible or trained joint combinations.']}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print('REPORT_COMPLETE',OUT,flush=True);print('SELECTED',SELECTED,json.dumps(selected['parameters']),flush=True);print('RANKING',json.dumps(rankings[SELECTED]),flush=True)
 for r in comparison:print('COMPARISON',json.dumps(r),flush=True)
if __name__=='__main__':main()
