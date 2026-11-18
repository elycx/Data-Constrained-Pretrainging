"""Conditional inference-budget effects using existing calibrated selections only."""
import csv,json,hashlib,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'reproduction/outputs/extra_inference';OUT=ROOT/'reproduction/outputs/inference_n_analysis';OUT.mkdir(exist_ok=True)
rows=list(csv.DictReader((BASE/'comparison.csv').open()))
for r in rows:
 for k in ['C','I','M','N','k','n_pool','kmax','per_model_inference_flops']:r[k]=int(r[k])
 for k in ['validation_nll','calibration_nll']:r[k]=float(r[k])
strata={}
for r in rows:strata.setdefault((r['pool'],r['method'],r['C'],r['M'],r['I']),[]).append(r)
opts=[]
for key,rs in sorted(strata.items()):
 rs=sorted(rs,key=lambda r:r['calibration_nll']);best,runner=rs[:2]
 S=max(r['n_pool']*r['per_model_inference_flops'] for r in rs)
 opts.append(dict(pool=key[0],method=key[1],C=key[2],M=key[3],I=key[4],N=best['N'],k=best['k'],validation_nll=best['validation_nll'],calibration_nll=best['calibration_nll'],pool_saturation_I=S,all_pools_fit=key[4]>=S,selected_pool_fits=best['I']>=best['n_pool']*best['per_model_inference_flops'],boundary=best['N'] in [min(r['N'] for r in rs),max(r['N'] for r in rs)],runner_N=runner['N'],calibration_margin=runner['calibration_nll']-best['calibration_nll'],validation_margin=runner['validation_nll']-best['validation_nll'],best_audit=best['audit_path'],runner_audit=runner['audit_path']))
primary=[r for r in opts if r['pool']=='matched' and r['method']=='weighted_greedy']
def fit(rs,kind):
 c=np.log([r['C']/1e17 for r in rs]);m=np.log([r['M'] for r in rs]);i=np.log([r['I']/1.2e9 for r in rs]);y=np.log([r['N']/1e6 for r in rs]);sat=np.log([min(r['I'],r['pool_saturation_I'])/1.2e9 for r in rs]);
 features={'CM':[c,m],'CMI':[c,m,i],'saturation':[c,m,sat],'interaction':[c,m,i,(c-m)*i]};names={'CM':['C','M'],'CMI':['C','M','I'],'saturation':['C','M','min(I,S)'],'interaction':['C','M','I','log(C/M)*log(I)']}
 x=np.column_stack([np.ones(len(rs))]+features[kind]);b=np.linalg.lstsq(x,y,rcond=None)[0];pred=x@b;cv=[];folds=[]
 for C in sorted(set(r['C'] for r in rs)):
  test=np.array([r['C']==C for r in rs]);bb=np.linalg.lstsq(x[~test],y[~test],rcond=None)[0];res=x[test]@bb-y[test];cv.extend(res);folds.append({'held_C':C,'coefficients':bb.tolist(),'log_rmse':float(np.sqrt(np.mean(res**2)))})
 return dict(A_million=float(np.exp(b[0])),coefficients=dict(zip(names[kind],map(float,b[1:]))),R2_log=float(1-np.sum((pred-y)**2)/np.sum((y-y.mean())**2)),log_rmse=float(np.sqrt(np.mean((pred-y)**2))),C_group_cv_log_rmse=float(np.sqrt(np.mean(np.array(cv)**2))),folds=folds)
def within(rs,restricted=False):
 groups={}
 for r in rs:
  if restricted and r['all_pools_fit']:continue
  groups.setdefault((r['C'],r['M']),[]).append(r)
 xx=[];yy=[];details=[]
 for (C,M),g in sorted(groups.items()):
  x=np.log([r['I'] for r in g]);y=np.log([r['N'] for r in g]);x-=x.mean();y-=y.mean()
  if np.sum(x*x)>0:details.append({'C':C,'M':M,'elasticity':float(x@y/(x@x)),'points':len(g)})
  xx.extend(x);yy.extend(y)
 x=np.array(xx);y=np.array(yy)
 return {'common_within_CM_elasticity':float(x@y/(x@x)),'by_CM':details}
fits={}
for pool in ['matched','native']:
 for method in ['weighted_greedy','paper_converged','paper30']:
  rs=[r for r in opts if r['pool']==pool and r['method']==method]
  fits[pool+'/'+method]={'models':{k:fit(rs,k) for k in ['CM','CMI','saturation','interaction']},'within':within(rs),'within_unsaturated':within(rs,True)}
# Conditional paired validation-block uncertainty for calibration winner vs runner-up.
rng=np.random.default_rng(20261117);audits={}
for r in primary:
 for k in ['best_audit','runner_audit']:
  p=r[k]
  if p not in audits:audits[p]=json.loads(Path(p).read_text())['val']
 a=audits[r['best_audit']];b=audits[r['runner_audit']];counts=np.array(a['block_counts']);assert np.array_equal(counts,b['block_counts'])
 diff=np.array(b['block_sums'])-np.array(a['block_sums']);ix=rng.integers(0,len(counts),size=(2000,len(counts)));sample=diff[ix].sum(1)/counts[ix].sum(1)
 r['conditional_val_margin_ci95']=np.quantile(sample,[.025,.975]).tolist()
# Changes across I within each fixed C/M.
changes=[]
for C,M in sorted(set((r['C'],r['M']) for r in primary)):
 g=sorted([r for r in primary if r['C']==C and r['M']==M],key=lambda r:r['I'])
 for a,b in zip(g,g[1:]):changes.append(dict(C=C,M=M,I_from=a['I'],I_to=b['I'],N_from=a['N'],N_to=b['N'],elasticity=float(np.log(b['N']/a['N'])/np.log(b['I']/a['I'])),direction=int(np.sign(b['N']-a['N'])),both_all_pools_fit=a['all_pools_fit'] and b['all_pools_fit']))
for name,rs in [('optima',opts),('adjacent_changes',changes)]:
 with (OUT/f'{name}.csv').open('w') as f:
  fields=list(dict.fromkeys(k for r in rs for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rs)
# Comparison of strategies at exactly the same design points.
lookup={(r['pool'],r['method'],r['C'],r['M'],r['I']):r for r in opts}
robust={}
for pool in ['matched','native']:
 for method in ['weighted_greedy','paper_converged','paper30']:
  alt=[lookup[(pool,method,r['C'],r['M'],r['I'])] for r in primary]
  robust[pool+'/'+method]={'different_N_from_primary':sum(a['N']!=b['N'] for a,b in zip(primary,alt)),'all_N_sequences_nondecreasing':all(within_group['direction']>=0 for within_group in []),'within_elasticity':fits[pool+'/'+method]['within']['common_within_CM_elasticity']}
  seqs={}
  for r in alt:seqs.setdefault((r['C'],r['M']),[]).append(r)
  robust[pool+'/'+method]['decreasing_adjacent_pairs']=sum(b['N']<a['N'] for g in seqs.values() for a,b in zip(sorted(g,key=lambda r:r['I']),sorted(g,key=lambda r:r['I'])[1:]))
  robust[pool+'/'+method].pop('all_N_sequences_nondecreasing')
fig,axes=plt.subplots(1,5,figsize=(18,4.4),sharey=True)
colors={1:'#2878b5',2:'#e77b20',4:'#369446'}
for ax,C in zip(axes,sorted(set(r['C'] for r in primary))):
 for M,col in colors.items():
  rs=sorted([r for r in primary if r['C']==C and r['M']==M],key=lambda r:r['I'])
  if not rs:continue
  ax.plot([r['I']/1e9 for r in rs],[r['N']/1e6 for r in rs],marker='o',color=col,label=f'M={M}')
  for r in rs:
   ax.annotate(f"k{r['k']}",(r['I']/1e9,r['N']/1e6),xytext=(0,6+9*(M==2)),textcoords='offset points',fontsize=6,color=col)
   if r['boundary']:ax.scatter(r['I']/1e9,r['N']/1e6,s=100,facecolors='none',edgecolors=col)
  # Saturation threshold depends on candidate count and decode cost, not validation.
  ax.axvline(rs[0]['pool_saturation_I']/1e9,color=col,linestyle=':',alpha=.35)
 ax.set(xscale='log',xlabel='I (GFLOPs/token)',title=f'C={C:.0e}');ax.grid(alpha=.2)

for ax,C in zip(axes,sorted(set(r['C'] for r in primary))):
 ticks=sorted(set(r['I']/1e9 for r in primary if r['C']==C))
 ax.set_xticks(ticks,[f'{v:g}' for v in ticks]);ax.minorticks_off()
axes[0].set_ylabel('Calibration-selected grid optimal N (M)');axes[0].legend(fontsize=8)
fig.suptitle('Solid: grid optima; dotted: entire pool fits for every N; rings: N-grid boundary',fontsize=10);fig.tight_layout();fig.savefig(OUT/'N_vs_I.png',dpi=180);fig.savefig(OUT/'N_vs_I.pdf');plt.close(fig)
# Gains per N, with independent row scales to show shape changes.
fig,axes=plt.subplots(2,3,figsize=(13,7))
for ax,(C,M) in zip(axes.flat,[(5*10**16,1),(10**17,1),(2*10**17,1),(4*10**17,1),(8*10**17,1),(8*10**17,2)]):
 rs=[r for r in rows if r['pool']=='matched' and r['method']=='weighted_greedy' and r['C']==C and r['M']==M]
 for N in sorted(set(r['N'] for r in rs)):
  g=sorted([r for r in rs if r['N']==N],key=lambda r:r['I']);ax.plot([r['I']/1e9 for r in g],[r['validation_nll'] for r in g],marker='o',label=f'{N/1e6:.1f}M')
 ax.set(xscale='log',xlabel='I (GFLOPs/token)',ylabel='Validation NLL',title=f'C={C:.0e}, M={M}');ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.2)

for ax in axes.flat:
 ticks=sorted(set(float(v) for line in ax.lines for v in line.get_xdata()));ax.set_xticks(ticks,[f'{v:g}' for v in ticks]);ax.minorticks_off()
fig.tight_layout();fig.savefig(OUT/'loss_vs_I_by_N.png',dpi=180);fig.savefig(OUT/'loss_vs_I_by_N.pdf');plt.close(fig)
summary={'slurm_job':os.getenv('SLURM_JOB_ID'),'source_sha256':hashlib.sha256((BASE/'comparison.csv').read_bytes()).hexdigest(),'primary_points':len(primary),'CM_strata':len(set((r['C'],r['M']) for r in primary)),'boundary_points':sum(r['boundary'] for r in primary),'all_pools_fit_points':sum(r['all_pools_fit'] for r in primary),'adjacent_changes':{str(d):sum(r['direction']==d for r in changes) for d in [-1,0,1]},'fits':fits,'robustness':robust,'primary_optima':primary,'caveats':['U fixed at 20M; single seed bundle.','I values use same models, calibration tokens and validation tokens; points are dependent.','Bootstrap fixes calibration selection and fitted weights; excludes training-seed and calibration-refitting uncertainty.','Clipped-I model uses sufficient whole-pool saturation threshold, not an estimated physical saturation law.','No guarantee of monotone N with I; finite k steps, candidate saturation, different grids confound a universal exponent.','C-group CV only has five groups; scores are diagnostic.']}
(OUT/'analysis.json').write_text(json.dumps(summary,indent=2))
print('ANALYSIS_COMPLETE',OUT)
print(json.dumps({k:summary[k] for k in ['primary_points','CM_strata','boundary_points','all_pools_fit_points','adjacent_changes','robustness']},indent=2))
print('MAIN_FITS',json.dumps(fits['matched/weighted_greedy'],indent=2))
