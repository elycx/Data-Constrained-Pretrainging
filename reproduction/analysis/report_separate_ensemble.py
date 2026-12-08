"""Summarize strict-baseline ensemble terms and controlled fixed-recipe k curves."""
import csv,json,math,hashlib,os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fit_paper_snapshot_law import ROOT,metrics,write_csv
from fit_strict_single_base import read_data
from fit_separate_ensemble_terms import OUT,SPECS,NAMES,inputs,gain_value,base_predict,selection_predict
SELECTED='shared_gate'
def main():
 points,bases,cfgs=read_data();x=inputs(points);y=np.array([r['validation_nll'] for r in points]);cache=json.loads((OUT/'base_fits.json').read_text());shapes=json.loads((OUT/'shape_summary.json').read_text());prepared=json.loads((OUT/'prepared.json').read_text());extra=json.loads((OUT/'additional_extrapolation.json').read_text());models={};comparison=[];predictions={}
 for name in SPECS:
  r=json.loads((OUT/f'fit_{name}.json').read_text());models[name]=r;comparison.append(dict(model=name,gain_parameters=len(r['gain']['free_parameters']),train_loss_RMSE=r['train_loss']['RMSE'],**{split+'_loss_RMSE':v['loss']['RMSE'] for split,v in r['cv'].items()},**{split+'_gain_RMSE':v['gain']['RMSE'] for split,v in r['cv'].items()}));predictions[name]=list(csv.DictReader((OUT/f'predictions_{name}.csv').open()))
 write_csv(OUT/'model_comparison.csv',comparison);r=models[SELECTED];p=np.array([r['gain']['parameters'][n] for n in NAMES]);parts=gain_value(x,p,SPECS[SELECTED],parts=True);full=cache['full'];bp=base_predict(x,full['base']);sp=selection_predict(x,full['selection']['constant']);pred=bp-sp-parts['total'];assert abs(metrics(y,pred)['RMSE']-r['train_loss']['RMSE'])<1e-10
 write_csv(OUT/'fitted_components.csv',[dict(C=v['C'],M=v['M'],N=v['N'],R=v['R'],B=v['B'],k=v['k'],actual=v['validation_nll'],base=float(bp[j]),selection=float(sp[j]),snapshot=float(parts['snapshot'][j]),deep=float(parts['deep'][j]),predicted=float(pred[j])) for j,v in enumerate(points)])
 # Identical N,R across M: B=5e16 is present for M=1,2,4 at all five fine sizes.
 dense=list(csv.DictReader((OUT/'dense_k_calibration.csv').open()))
 for q in dense:
  for key in ['C','M','N','B','k','requested_k']:q[key]=int(q[key])
  for key in ['R','calibration_gain','seed0_reference_gain']:q[key]=float(q[key])
 Ns=sorted(set(v['N'] for v in points if v['N']<=50921472));colors={1:'#2878b5',2:'#e77b20',4:'#369446'}
 fig,axes=plt.subplots(1,5,figsize=(19,4.5),sharey=True)
 for ax,N in zip(axes,Ns):
  dd=[v for v in dense if v['N']==N and v['B']==50000000000000000]
  for M,col in colors.items():
   q=sorted([v for v in dd if v['M']==M],key=lambda v:v['requested_k']);ax.plot([v['k'] for v in q],[v['seed0_reference_gain'] for v in q],color=col,linestyle='--',alpha=.7,label=f'M={M}')
   actual=sorted([v for v in points if v['N']==N and v['B']==50000000000000000 and v['M']==M],key=lambda v:v['k']);ax.scatter([v['k'] for v in actual],[v['single_val']-v['validation_nll'] for v in actual],color=col,s=18)
   if actual:
    kk=np.linspace(1,max(v['k'] for v in actual),120);xx=np.repeat(inputs(actual[:1]),len(kk),axis=0);xx[:,3]=kk;ax.plot(kk,selection_predict(xx,full['selection']['constant'])+gain_value(xx,p,SPECS[SELECTED]),color=col)
  ax.set(xlabel='Total executed snapshots k',title=f'N={N/1e6:.1f}M, R={dd[0]["R"]:.2f}');ax.grid(alpha=.2)
 axes[0].set_ylabel('Gain relative to canonical seed0 single');axes[0].legend(fontsize=8);fig.suptitle('Same per-trajectory recipe B=5e16: dashed calibration path, points validation, solid fitted gain',fontsize=11);fig.tight_layout();fig.savefig(OUT/'controlled_M_k_curves.png',dpi=180);fig.savefig(OUT/'controlled_M_k_curves.pdf');plt.close(fig)
 # Fixed M single-N examples and fitted k shapes; one profile is not silently treated as all conditions.
 fig,axes=plt.subplots(1,3,figsize=(13,4.3))
 for ax,M in zip(axes,[1,2,4]):
  selected=[q for q in dense if q['N']==29933568 and q['B']==50000000000000000 and q['M']==M];kdict={}
  for q in selected:kdict[q['k']]=max(q['calibration_gain'],kdict.get(q['k'],-1))
  kk=np.array(sorted(kdict),float);gg=np.array([kdict[int(k)] for k in kk]);ax.plot(kk,gg,'ko',ms=4,label='Observed calibration');curvefits=list(csv.DictReader((OUT/'fixed_curve_shape_fits.csv').open()))
  from fit_fixed_M_k_shapes import predict as shape_predict
  grid=np.linspace(1,max(kk),150)
  for shape in ['power','exponential','rational']:
   fitrow=next(v for v in curvefits if v['form']==shape and int(v['N'])==29933568 and int(v['C'])//int(v['M'])==50000000000000000 and int(v['M'])==M);pp=np.array(json.loads(fitrow['parameters']));ax.plot(grid,shape_predict(grid,pp,shape),label=shape)
  ax.set(xlabel='k',ylabel='Gain from pooled best single',title=f'N=29.9M, R=12.30, M={M}');ax.grid(alpha=.2)
 axes[0].legend(fontsize=7);fig.suptitle('Fixed-M k-shape comparisons; illustrations fitted on the displayed calibration curves',fontsize=10);fig.tight_layout();fig.savefig(OUT/'k_shape_comparison.png',dpi=180);fig.savefig(OUT/'k_shape_comparison.pdf');plt.close(fig)
 # Full 13 C/M panel validation overlay, all configurations visible.
 allNs=sorted(set(v['N'] for v in points));Cs=sorted(set(v['C'] for v in points));pal={n:plt.cm.tab10(j) for j,n in enumerate(allNs)};fig,axes=plt.subplots(3,5,figsize=(23,12))
 for ri,M in enumerate([1,2,4]):
  for ci,C in enumerate(Cs):
   ax=axes[ri,ci];vv=[v for v in points if v['C']==C and v['M']==M]
   if not vv:ax.text(.5,.5,'Not measured',ha='center',va='center',transform=ax.transAxes);ax.axis('off');continue
   for N in sorted(set(v['N'] for v in vv)):
    aa=sorted([v for v in vv if v['N']==N],key=lambda v:v['k']);ax.scatter([v['k'] for v in aa],[v['averaging_gain'] for v in aa],s=14,color=pal[N]);kk=np.linspace(1,max(v['k'] for v in aa),120);xx=np.repeat(inputs(aa[:1]),len(kk),axis=0);xx[:,3]=kk;ax.plot(kk,gain_value(xx,p,SPECS[SELECTED]),color=pal[N]);dd=[q for q in dense if q['C']==C and q['M']==M and q['N']==N];ax.plot([q['k'] for q in dd],[q['calibration_gain'] for q in dd],color=pal[N],linestyle='--',alpha=.4)
   ax.set(title=f'C={C:.0e}, M={M}',xlabel='k',ylabel='Averaging gain (selection excluded)');ax.grid(alpha=.2)
 handles=[plt.Line2D([0],[0],color=pal[N],label=f'N={N/1e6:.1f}M') for N in allNs];fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.975),ncol=7);fig.suptitle('All measured C/M: points validation, solid fitted gain, dashed dense calibration',y=.995);fig.tight_layout(rect=(0,0,1,.94));fig.savefig(OUT/'fixed_M_k_fitted.png',dpi=150);fig.savefig(OUT/'fixed_M_k_fitted.pdf');plt.close(fig)
 # Shape summary fractions use only curves that actually reach >=8 members.
 fractions={}
 for M in [1,2,4]:
  a=[]
  for c in cfgs:
   if c['M']!=M:continue
   dd=[q for q in dense if (q['C'],q['M'],q['N'])==(c['C'],M,c['N'])];maxk=max(q['k'] for q in dd);gmax=max(q['calibration_gain'] for q in dd)
   if maxk<8 or gmax<=0:continue
   a.append([max(q['calibration_gain'] for q in dd if q['k']<=k)/gmax for k in [2,4]])
  fractions[M]={'curves_reaching_k8':len(a),'median_gain_fraction_at_k2':float(np.median([v[0] for v in a])),'median_gain_fraction_at_k4':float(np.median([v[1] for v in a]))}
 # Selection ablation and N ranking use exactly the original measured I choices.
 ranking={};ablations={};raw=list(csv.DictReader((ROOT/'reproduction/outputs/extra_inference/comparison.csv').open()));igroups={}
 for v in raw:
  if v['pool']=='matched' and v['method']=='weighted_greedy':
   for key in ['C','M','N','k','I']:v[key]=int(v[key])
   v['validation_nll']=float(v['validation_nll']);igroups.setdefault((v['C'],v['M'],v['I']),[]).append(v)
 for split in ['C','N','B','config5']:
  vv=[v for v in predictions[SELECTED] if v['split']==split];a=np.array([float(v['actual']) for v in vv]);pr=np.array([float(v['predicted']) for v in vv]);no_selection=pr+np.array([float(v['predicted_selection']) for v in vv]);ablations[split]={'with_selection_RMSE':metrics(a,pr)['RMSE'],'without_selection_RMSE':metrics(a,no_selection)['RMSE']}
  if split in ['C','B']:
   look={tuple(int(v[key]) for key in ['C','M','N','k']):float(v['predicted']) for v in vv};hits=0;reg=[]
   for aa in igroups.values():
    best=min(aa,key=lambda v:v['validation_nll']);predbest=min(aa,key=lambda v:look[(v['C'],v['M'],v['N'],v['k'])]);hits+=best['N']==predbest['N'];reg.append(predbest['validation_nll']-best['validation_nll'])
   ranking[split]={'hits':hits,'total':len(igroups),'mean_regret':float(np.mean(reg)),'max_regret':max(reg)}
 costs=json.loads((ROOT/'reproduction/outputs/paper_snapshot_law/summary.json').read_text())['architecture_train_flops_per_padded_token'];summary={'slurm_job':os.getenv('SLURM_JOB_ID'),'selected_model':SELECTED,'base_parameters':full['base']['parameters'],'selection_H':full['selection']['constant']['H'],'gain_parameters':r['gain']['parameters'],'base_diagnostics':full['base'],'base_standalone_CV':cache['standalone_base_cv'],'models':models,'comparison':comparison,'shape_summary':shapes,'observed_gain_fractions':fractions,'preparation':prepared,'additional_extrapolation':extra,'selection_ablation':ablations,'N_ranking':ranking,'architecture_train_flops_per_padded_token':costs,'source_sha256':hashlib.sha256((ROOT/'reproduction/outputs/extra_inference/comparison.csv').read_bytes()).hexdigest(),'notes':['Strict k=M=1 baseline is frozen paper form refit to33 seed0 recipes, never adjusted by ensemble labels.','A separate selection term models M>1,k=1; validation selection gain is not always positive.','k is total executed positive-weight snapshots, not snapshots per trajectory.','Calibration path shape study has1100 points, while final gain regressions use227 validation points and57 pooled best-single references.','Baseline kappa is on the official-style upper bound3; parameter interpretation is uncertain.','Candidate k curves can end early because pools are finite; inferred asymptotes/exponents of short curves are weak.','Only M1/2/4 observed. The held-M4 diagnostic fixes mu externally to1.12 because training M1/2 alone cannot separately identify F and mu.','Cross-validation/model choice remains exploratory, one seed bundle, no independent external test.','The formal function is defined for k,M>=1, but empirical support is limited to feasible pools and observed M<=4,k<=50.']};(OUT/'summary.json').write_text(json.dumps(summary,indent=2));print('SEPARATE_ENSEMBLE_REPORT_COMPLETE',OUT,flush=True);print('GAIN_FRACTIONS',json.dumps(fractions),flush=True);print('RANKING',json.dumps(ranking),flush=True)
if __name__=='__main__':main()
