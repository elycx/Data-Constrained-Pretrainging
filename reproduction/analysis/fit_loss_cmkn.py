"""Descriptive loss(C,M,k,N), deduplicated within a fixed selection policy."""
import csv,json,hashlib,os
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'reproduction/outputs/extra_inference/comparison.csv';OUT=ROOT/'reproduction/outputs/loss_cmkn_fit';OUT.mkdir(exist_ok=True)
raw=list(csv.DictReader(SRC.open()))
for r in raw:
 for k in ['C','M','k','N','I']:r[k]=int(r[k])
 for k in ['validation_nll','calibration_nll']:r[k]=float(r[k])
def unique(rs):
 out={}
 for r in rs:
  key=(r['C'],r['M'],r['N'],r['audit_path'])
  if key not in out:out[key]=dict(r,Is=[r['I']])
  else:out[key]['Is'].append(r['I'])
 return list(out.values())
primary=unique([r for r in raw if r['pool']=='matched' and r['method']=='weighted_greedy'])
with (OUT/'deduplicated_primary.csv').open('w') as f:
 fields=['C','M','k','N','validation_nll','calibration_nll','Is','audit_path'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(primary)
def data(rs,target='validation_nll'):
 x=np.log([[r['C']/1e17,r['M'],r['k']/4,r['N']/3e7] for r in rs]);y=np.array([r[target] for r in rs]);return x,y
# Positive additive terms; final term permits independent-run diversity to help.
# E + A n^-a + B (n*m/c)^b + D k^-d * m^-eta (k normalized to 4).
BOUNDS=(np.array([0,0,.01,0,.01,0,.01,0.]),np.array([5,10,3,10,3,10,3,3.]))
def power_predict(x,p,diversity=True):
 c,m,k,n=x.T;E,A,a,B,b,D,d=p[:7];eta=p[7] if diversity else 0.
 return E+A*np.exp(-a*n)+B*np.exp(b*(n+m-c))+D*np.exp(-d*k-eta*m)
def poly_design(x,kind):
 cols=[np.ones(len(x))]+[x[:,j] for j in range(4)];names=['intercept','log_c','log_m','log_k4','log_n30']
 if kind in ['log_quadratic','log_separable_quadratic']:
  for j in range(4):
   for k in range(j,4):
    if kind=='log_separable_quadratic' and j!=k:continue
    cols.append(x[:,j]*x[:,k]);names.append(f'{names[j+1]}*{names[k+1]}')
 return np.column_stack(cols),names
KINDS=['log_linear','log_separable_quadratic','log_quadratic','power','power_diversity','generalized_power']
def generalized_predict(x,p):
 c,m,k,n=x.T;E,A,a,B,b,mu,beta,D,d,eta=p
 return E+A*np.exp(-a*n)+B*np.exp(b*n+mu*m-beta*c)+D*np.exp(-d*k-eta*m)
def fit(x,y,kind,starts=8):
 if kind=='generalized_power':
  rng=np.random.default_rng(59);best=None
  lo=[0,0,.01,0,.01,0,.01,0,.01,0];hi=[5,10,3,10,3,3,3,10,3,3]
  for j in range(starts):
   p0=np.array([3.7,.25,.6,.12,1,1,1,.05,1,.1]) if j==0 else np.array([rng.uniform(2.5,4),rng.uniform(.02,.7),rng.uniform(.1,1),rng.uniform(.02,.7),rng.uniform(.1,1.5),rng.uniform(.1,1.5),rng.uniform(.1,1.5),rng.uniform(.02,.4),rng.uniform(.1,1),rng.uniform(.01,.8)])
   res=least_squares(lambda p:generalized_predict(x,p)-y,p0,bounds=(lo,hi),max_nfev=4000,ftol=1e-10,xtol=1e-10,gtol=1e-10)
   if best is None or np.sum(res.fun**2)<np.sum(best.fun**2):best=res
  return best.x,{'success':bool(best.success),'jacobian_condition':float(np.linalg.cond(best.jac)),'active_bounds':best.active_mask.tolist(),'coefficient_names':['E','A','alpha','B','b_N','mu_M','beta_C','D','delta','eta']}
 if kind.startswith('log_'):
  X,names=poly_design(x,kind);p=np.linalg.lstsq(X,y,rcond=None)[0];return p,{'coefficient_names':names,'rank':int(np.linalg.matrix_rank(X)),'condition_number':float(np.linalg.cond(X))}
 rng=np.random.default_rng(167);best=None;dim=8 if kind=='power_diversity' else 7
 initial=[np.array([3.6,.2,.3,.2,.6,.1,.5,.2])[:dim]]
 for _ in range(starts-1):initial.append(np.array([rng.uniform(2.5,4),rng.uniform(.02,.7),rng.uniform(.1,1),rng.uniform(.02,.7),rng.uniform(.1,1),rng.uniform(.02,.4),rng.uniform(.1,1),rng.uniform(.01,.8)])[:dim])
 for p0 in initial:
  res=least_squares(lambda p:power_predict(x,p,dim==8)-y,p0,bounds=(BOUNDS[0][:dim],BOUNDS[1][:dim]),max_nfev=3000,ftol=1e-10,xtol=1e-10,gtol=1e-10)
  if best is None or np.sum(res.fun**2)<np.sum(best.fun**2):best=res
 return best.x,{'success':bool(best.success),'jacobian_condition':float(np.linalg.cond(best.jac)),'active_bounds':best.active_mask.tolist(),'coefficient_names':['E','A','alpha','B','beta','D','delta','eta'][:dim]}
def predict(x,p,kind):
 if kind=='generalized_power':return generalized_predict(x,p)
 if kind.startswith('log_'):return poly_design(x,kind)[0]@p
 return power_predict(x,p,kind=='power_diversity')
def metrics(y,p):
 return {'RMSE':float(np.sqrt(np.mean((p-y)**2))),'MAE':float(np.mean(np.abs(p-y))),'max_abs_error':float(np.max(np.abs(p-y))),'R2':float(1-np.sum((p-y)**2)/np.sum((y-y.mean())**2))}
x,y=data(primary);models={};predictions=[]
for kind in KINDS:
 p,details=fit(x,y,kind,12);yp=predict(x,p,kind);entry={'coefficients':dict(zip(details['coefficient_names'],map(float,p))),'diagnostics':details,'train':metrics(y,yp),'cv':{}}
 for split in ['C','N','config5']:
  if split=='config5':
   configs=sorted(set((r['C'],r['M'],r['N']) for r in primary));perm=np.random.default_rng(73).permutation(len(configs));mapping={configs[v]:j%5 for j,v in enumerate(perm)};groups=np.array([mapping[(r['C'],r['M'],r['N'])] for r in primary])
  else:groups=np.array([r[split] for r in primary])
  cv=np.empty_like(y);folds=[]
  for group in sorted(set(groups)):
   te=groups==group;pp,dd=fit(x[~te],y[~te],kind,4);cv[te]=predict(x[te],pp,kind)
   folds.append({'held_group':int(group),'test_n':int(te.sum()),'metrics':metrics(y[te],cv[te]),'coefficients':dict(zip(dd['coefficient_names'],map(float,pp)))})
  entry['cv'][split]={'metrics':metrics(y,cv),'folds':folds}
  for r,actual,estimated in zip(primary,y,cv):predictions.append({'model':kind,'split':split,**{k:r[k] for k in ['C','M','N','k']},'actual':float(actual),'predicted':float(estimated)})
 models[kind]=entry
 print(kind,json.dumps({'train':entry['train'],'cv':{k:v['metrics'] for k,v in entry['cv'].items()},'coefficients':entry['coefficients'],'diagnostics':details}),flush=True)
# Non-uniqueness due to strategy/weights at fixed four inputs.
collisions={}
for r in raw:collisions.setdefault((r['C'],r['M'],r['k'],r['N']),[]).append(r)
spreads=[]
for key,rs in collisions.items():
 vals=[r['validation_nll'] for r in rs];spreads.append(dict(zip(['C','M','k','N'],key),range=max(vals)-min(vals),n_distinct_mixtures=len(set(r['audit_path'] for r in rs))))
spreads.sort(key=lambda r:r['range'],reverse=True)
# Refit same family separately on alternate methods/pools, no pooling repeated observations.
sensitivity={}
for pool,method in [('matched','paper_converged'),('native','weighted_greedy')]:
 rs=unique([r for r in raw if r['pool']==pool and r['method']==method]);xx,yy=data(rs)
 sensitivity[pool+'/'+method]={}
 for kind in ['log_quadratic','power_diversity']:
  p,d=fit(xx,yy,kind,8);sensitivity[pool+'/'+method][kind]={'n':len(rs),'coefficients':dict(zip(d['coefficient_names'],map(float,p))),'train':metrics(yy,predict(xx,p,kind))}
# Calibration fit is a target-sensitivity check, not independent validation.
xx,yy=data(primary,'calibration_nll');calibration={}
for kind in ['log_quadratic','power_diversity']:
 p,d=fit(xx,yy,kind,8);calibration[kind]={'coefficients':dict(zip(d['coefficient_names'],map(float,p))),'train':metrics(yy,predict(xx,p,kind))}
with (OUT/'cv_predictions.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
with (OUT/'same_inputs_loss_spread.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(spreads[0]));w.writeheader();w.writerows(spreads)
fig,axes=plt.subplots(2,3,figsize=(13,8))
for ax,kind in zip(axes.flat,KINDS):
 pp=[r for r in predictions if r['model']==kind and r['split']=='C'];a=np.array([r['actual'] for r in pp]);b=np.array([r['predicted'] for r in pp]);ax.scatter(a,b,c=np.log10([r['C'] for r in pp]),s=14,cmap='viridis');lo=min(a.min(),b.min());hi=max(a.max(),b.max());ax.plot([lo,hi],[lo,hi],'k--');ax.set(title=f"{kind}: RMSE={models[kind]['cv']['C']['metrics']['RMSE']:.4f}",xlabel='Observed validation NLL',ylabel='Leave-C-out prediction')
fig.tight_layout();fig.savefig(OUT/'model_comparison.png',dpi=180);fig.savefig(OUT/'model_comparison.pdf');plt.close(fig)
report={'source':str(SRC),'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),'slurm_job':os.getenv('SLURM_JOB_ID'),'raw_primary_records':sum(r['pool']=='matched' and r['method']=='weighted_greedy' for r in raw),'unique_primary_records':len(primary),'unique_configs':len(set((r['C'],r['M'],r['N']) for r in primary)),'normalization':{'c':'C/1e17','m':'M','k4':'k/4','n30':'N/30e6','logs':'natural'},'models':models,'target_sensitivity_calibration':calibration,'selection_sensitivity':sensitivity,'same_inputs_max_loss_spread':spreads[:10],'ranges':{k:[min(r[k] for r in primary),max(r[k] for r in primary)] for k in ['C','M','N','k']},'caveats':['U=20M only; one seed bundle, architecture and recipe fixed.','k is selected, not randomized independently of C/M/N; coefficients are predictive associations.','Different members and weights can yield different loss for same C/M/k/N. Fix selection policy for primary fit.','Validation loss is now used as regression response: these are exploratory fits, not a new independent test.','Deduplicating same mixture avoids repeating saturated I observations; configs with more unique k still contribute more rows.','Leave-C/N-out splits test budget/size transfer; configs may share trajectories, so config5 is not independent-seed validation.','Power-law offset E and exponents may be weakly identifiable; inspect boundaries, fold variability and Jacobian condition.','Quadratic polynomial is local; no claimed global optimum or asymptotic scaling law.']}
(OUT/'fit_results.json').write_text(json.dumps(report,indent=2));print('FIT_COMPLETE',OUT,flush=True)
