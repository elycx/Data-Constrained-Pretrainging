"""Publish diagnosis, honest model comparisons, and all C/M gain panels."""
import csv,json,os,math,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fit_paper_snapshot_law import ROOT,load_rows,write_csv,metrics
from fit_law_alternatives import OUT,SPECS,rows_inputs,evaluate
from fit_two_stage_law import base_value,gain_value
STAGE='two_stage_bounded_gate_basehuber';JOINT='bounded_huber'
def main():
 _,rows=load_rows();x=rows_inputs(rows);y=np.array([r['validation_nll'] for r in rows]);models={}
 for path in sorted(OUT.glob('fit_*.json')):
  r=json.loads(path.read_text());models[r['name']]=r
 comparisons=[];allcv=[]
 for name,r in models.items():
  a={'model':name,'oracle':bool(r['specification'].get('oracle')),'extra_single_targets':bool(r['specification'].get('two_stage')),'train_RMSE':r['train']['RMSE']}
  for split in ['C','N','B','config5']:a[split+'_RMSE']=r['cv'][split]['metrics']['RMSE']
  comparisons.append(a);allcv+=list(csv.DictReader((OUT/f'cv_{name}.csv').open()))
 write_csv(OUT/'model_comparison.csv',comparisons)
 for r in allcv:
  for k in ['C','M','N','k','B']:r[k]=int(r[k])
  for k in ['actual','predicted']:r[k]=float(r[k])
 lookup={(r['model'],r['split'],r['C'],r['M'],r['N'],r['k']):r['predicted'] for r in allcv}
 raw=list(csv.DictReader((ROOT/'reproduction/outputs/extra_inference/comparison.csv').open()));groups={}
 for r in raw:
  if r['pool']=='matched' and r['method']=='weighted_greedy':
   for k in ['C','M','N','k','I']:r[k]=int(r[k])
   r['validation_nll']=float(r['validation_nll']);groups.setdefault((r['C'],r['M'],r['I']),[]).append(r)
 rankings={}
 for name in models:
  rankings[name]={}
  for split in ['C','B']:
   hits=0;reg=[]
   for rs in groups.values():
    actual=min(rs,key=lambda r:r['validation_nll']);estimated=min(rs,key=lambda r:lookup[(name,split,r['C'],r['M'],r['N'],r['k'])]);hits+=actual['N']==estimated['N'];reg.append(estimated['validation_nll']-actual['validation_nll'])
   rankings[name][split]={'N_matches':hits,'total':len(groups),'mean_validation_regret':float(np.mean(reg)),'max_validation_regret':float(max(reg))}
 stage=models[STAGE];pb=np.array(list(stage['base']['parameters'].values()));pg=np.array(list(stage['gain']['parameters'].values()));joint=models[JOINT];pj=np.array(list(joint['parameters'].values()))
 def stage_pred(xx):return base_value(xx,pb,'bounded')-gain_value(xx,pg,True)
 assert abs(metrics(y,stage_pred(x))['RMSE']-stage['train']['RMSE'])<1e-10
 enrich=list(csv.DictReader((OUT/'enriched_points.csv').open()));baselines=list(csv.DictReader((OUT/'single_baselines.csv').open()));bs={}
 for r in baselines:
  for k in ['C','M','N','B']:r[k]=int(r[k])
  for k in ['R','baseline_val']:r[k]=float(r[k])
  bs[(r['C'],r['M'],r['N'])]=r
 newcv=[r for r in allcv if r['model']==STAGE and r['split']=='C'];base_new=[];gain_new=[]
 for r in csv.DictReader((OUT/f'cv_{STAGE}.csv').open()):
  if r['split']=='C':base_new.append(float(r['base_error']));gain_new.append(float(r['gain_error']))
 diagnostic=json.loads((OUT/'diagnostics.json').read_text());diagnostic['new_base_C_cv_RMSE']=float(np.sqrt(np.mean(np.array(base_new)**2)));diagnostic['new_gain_C_cv_RMSE']=float(np.sqrt(np.mean(np.array(gain_new)**2)));diagnostic['new_base_gain_error_correlation']=float(np.corrcoef(base_new,gain_new)[0,1])
 # Data coverage and conservative leave-B-out residuals; all points count once per distinct mixture.
 colors={1:'#2878b5',2:'#e77b20',4:'#369446'};fig,axes=plt.subplots(1,3,figsize=(16,4.8))
 for M,col in colors.items():
  bb=[r for r in baselines if r['M']==M];axes[0].scatter([r['N']/1e6 for r in bb],[r['R'] for r in bb],label=f'M={M}',color=col,marker={1:'o',2:'s',4:'^'}[M])
  for ax,name in zip(axes[1:],['power_huber',STAGE]):
   rr=[r for r in allcv if r['model']==name and r['split']=='B' and r['M']==M];ax.scatter([float(rows[j]['R']) for j in range(len(rows)) if rows[j]['M']==M],[r['predicted']-r['actual'] for r in rr],s=16,color=col,alpha=.7)
 axes[0].set(xscale='log',yscale='log',xlabel='N (million parameters)',ylabel='Actual epochs R',title='Observed training coverage (57 configurations)');axes[0].legend()
 for ax,title in zip(axes[1:],['Old law: leave-trajectory-budget-out','Two-stage candidate: same held-out budgets']):ax.set(xscale='log',xlabel='Actual epochs R',ylabel='Predicted - observed validation NLL',title=title);ax.axhline(0,color='black',linestyle='--');ax.set_ylim(-.27,.53)
 for ax in axes:ax.grid(alpha=.2)
 fig.tight_layout();fig.savefig(OUT/'coverage_and_residuals.png',dpi=170);fig.savefig(OUT/'coverage_and_residuals.pdf');plt.close(fig)
 # Single curves without the k confound; all seven N values shown.
 Ns=sorted(set(r['N'] for r in baselines));old=models['power_huber'];po=np.array(list(old['parameters'].values()));fig,axes=plt.subplots(2,4,figsize=(16,8))
 for ax,N in zip(axes.flat,Ns):
  rr=[r for r in baselines if r['N']==N]
  for M,col in colors.items():
   aa=[r for r in rr if r['M']==M];ax.scatter([r['R'] for r in aa],[r['baseline_val'] for r in aa],marker={1:'o',2:'s',4:'^'}[M],color=col,label=f'Observed, M={M}')
  R=np.geomspace(min(r['R'] for r in rr),max(r['R'] for r in rr),120);xx=np.column_stack([np.full(len(R),N/3e7),R/16,np.ones(len(R)),np.ones(len(R)),np.ones(len(R)),np.ones(len(R)),np.ones(len(R)),np.ones(len(R))]);ax.plot(R,evaluate(xx,po,old['specification']),'k--',label='Old power baseline');ax.plot(R,base_value(xx,pb,'bounded'),color='#b31c57',label='New bounded baseline');ticks=[v for v in [1,2,4,8,16,32,64,128] if min(R)<=v<=max(R)]
  ax.set(xscale='log',xlabel='Actual epochs R',ylabel='Best-single validation NLL',title=f'N={N/1e6:.1f}M');ax.set_xticks(ticks,[str(v) for v in ticks]);ax.minorticks_off();ax.grid(alpha=.2)
 axes.flat[-1].axis('off');axes.flat[0].legend(fontsize=6);fig.tight_layout();fig.savefig(OUT/'single_curves_comparison.png',dpi=170);fig.savefig(OUT/'single_curves_comparison.pdf');plt.close(fig)
 # The controlled short-R example: fixed N, M and k, rather than a confounded global scatter.
 N=50921472;bb=[r for r in baselines if r['N']==N];example=[r for r in rows if r['N']==N and r['M']==4 and r['k']==4];fig,axes=plt.subplots(1,2,figsize=(11,4.5))
 R=np.geomspace(min(r['R'] for r in bb),max(r['R'] for r in bb),120);xx=np.column_stack([np.full(len(R),N/3e7),R/16,np.ones(len(R)),np.ones(len(R)),np.ones(len(R)),np.ones(len(R)),np.ones(len(R)),np.ones(len(R))]);axes[0].scatter([r['R'] for r in bb],[r['baseline_val'] for r in bb],color='black',label='Observed single baseline');axes[0].plot(R,evaluate(xx,po,old['specification']),'--',label='Old power baseline');axes[0].plot(R,base_value(xx,pb,'bounded'),label='New bounded baseline');axes[0].set(xscale='log',xlabel='R',ylabel='Best-single NLL',title='N=50.9M: baseline curvature')
 R=np.geomspace(min(r['R'] for r in example),max(r['R'] for r in example),100);xx=np.column_stack([np.full(len(R),N/3e7),R/16,np.full(len(R),4),np.full(len(R),4),np.ones(len(R)),np.ones(len(R)),np.full(len(R),4),np.full(len(R),4)]);single_x=xx.copy();single_x[:,3]=1;oldgain=evaluate(single_x,po,old['specification'])-evaluate(xx,po,old['specification']);axes[1].plot(R,oldgain,'--',label='Old gain model');axes[1].plot(R,gain_value(xx,pg,True),label='Training-gated gain');actual=[]
 for r in sorted(example,key=lambda r:r['R']):
  g=bs[(r['C'],r['M'],r['N'])]['baseline_val']-r['validation_nll'];actual.append(dict(R=r['R'],gain=g));axes[1].scatter(r['R'],g,color='black');axes[1].annotate(f"{g:.3f}",(r['R'],g),xytext=(0,8),ha='center',textcoords='offset points',fontsize=8)
 axes[1].set(xlabel='R',ylabel='L(best single) - L(ensemble)',title='Fixed N=50.9M, M=4, k=4')
 axes[0].set_xticks([2,4,8,16],['2','4','8','16']);axes[0].minorticks_off();axes[1].margins(x=.09,y=.13)
 for ax in axes:ax.legend(fontsize=7);ax.grid(alpha=.2)
 fig.suptitle('Illustrative full-data fits; predictive scores use held-out folds',fontsize=10);fig.tight_layout();fig.savefig(OUT/'short_training_failure.png',dpi=180);fig.savefig(OUT/'short_training_failure.pdf');plt.close(fig)
 # Every measured C/M combination, not only representative examples.
 Cs=sorted(set(r['C'] for r in rows));palette={n:plt.cm.tab10(j) for j,n in enumerate(Ns)};fig,axes=plt.subplots(3,5,figsize=(23,12))
 for ri,M in enumerate([1,2,4]):
  for ci,C in enumerate(Cs):
   ax=axes[ri,ci];rr=[r for r in rows if r['C']==C and r['M']==M]
   if not rr:ax.text(.5,.5,'Not measured',ha='center',va='center',transform=ax.transAxes);ax.set_axis_off();continue
   for N in sorted(set(r['N'] for r in rr)):
    aa=sorted([r for r in rr if r['N']==N],key=lambda r:r['k']);kg=np.geomspace(min(r['k'] for r in aa),max(r['k'] for r in aa),100);xx=np.repeat(rows_inputs(aa[:1]),len(kg),axis=0);xx[:,3]=kg;obs=[bs[(C,M,N)]['baseline_val']-r['validation_nll'] for r in aa];ax.plot([r['k'] for r in aa],obs,'o',ms=3,color=palette[N]);ax.plot(kg,gain_value(xx,pg,True),color=palette[N],label=f'{N/1e6:.1f}M')
   ax.set(xlabel='k',ylabel='Observed / fitted ensemble gain',title=f'C={C:.0e}, M={M}');ax.grid(alpha=.2)
 handles=[plt.Line2D([0],[0],color=palette[n],label=f'N={n/1e6:.1f}M') for n in Ns];fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.975),ncol=7,fontsize=9);fig.suptitle('All 13 measured C/M combinations: points observed, lines training-gated gain model',y=.995,fontsize=12);fig.tight_layout(rect=(0,0,1,.94));fig.savefig(OUT/'gain_curves_all_CM.png',dpi=150);fig.savefig(OUT/'gain_curves_all_CM.pdf');plt.close(fig)
 # Error decomposition supports diagnosis rather than blaming weights by default.
 fig,ax=plt.subplots(figsize=(7,4));labels=['Baseline L1','Ensemble gain','Total loss'];a=[diagnostic['base_C_cv_RMSE'],diagnostic['gain_C_cv_RMSE'],diagnostic['total_C_cv_RMSE']];b=[diagnostic['new_base_C_cv_RMSE'],diagnostic['new_gain_C_cv_RMSE'],stage['cv']['C']['metrics']['RMSE']];pos=np.arange(3);ax.bar(pos-.18,a,.36,label='Old joint fit');ax.bar(pos+.18,b,.36,label='Two-stage candidate');ax.set_xticks(pos,labels);ax.set(ylabel='Leave-C-out RMSE (NLL)',title='Learning-curve error remains the larger component');ax.legend();fig.tight_layout();fig.savefig(OUT/'component_errors.png',dpi=180);plt.close(fig)
 nested=json.loads((OUT/'nested_validation.json').read_text());costs=json.loads((ROOT/'reproduction/outputs/paper_snapshot_law/summary.json').read_text())['architecture_train_flops_per_padded_token']
 summary={'slurm_job':os.getenv('SLURM_JOB_ID'),'source_sha256':hashlib.sha256((ROOT/'reproduction/outputs/extra_inference/comparison.csv').read_bytes()).hexdigest(),'diagnostics':diagnostic,'models':models,'comparison':comparisons,'ranking':rankings,'nested_validation':nested,'working_joint_model':JOINT,'working_structured_model':STAGE,'architecture_train_flops_per_padded_token':costs,'short_R_fixed_N_M_k':actual,'caveats':['This is model diagnosis and exploratory selection on one fixed-U seed bundle, not a newly validated scaling law.','Two-stage models use 57 additional existing single-baseline targets, available only for training-fold configurations. Improvements are not attributable to functional form alone.','Oracle weight-effective counts are unavailable at allocation time and do not measure output correlations.','Leave-B-out removes shared per-trajectory-budget recipes, but does not create independent seeds.','Nested candidate families themselves were selected after seeing these data; nested validation is conservative evidence, not a fresh external test.','The bounded single-model baseline does not guarantee every joint/gain extrapolation remains physically valid outside the observed range.','Full-data illustration curves are not out-of-fold predictions.']}
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2));print('DIAGNOSTIC_REPORT_COMPLETE',OUT,flush=True);print('WORKING',JOINT,STAGE,'nested B',nested['metrics'],flush=True)
if __name__=='__main__':main()
