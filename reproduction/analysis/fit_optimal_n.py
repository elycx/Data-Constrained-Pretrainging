import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reproduction/outputs/optimal_n_fit'; OUT.mkdir(exist_ok=True)
rows=[]; sources={}
for exp in ['u20_cim_fine','u20_cim_high']:
 p=ROOT/f'reproduction/outputs/{exp}/report/optima.csv'
 sources[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 for r in csv.DictReader(p.open()):
  r['experiment']=exp; rows.append(r)
with (OUT/'merged_optima.csv').open('w') as f:
 fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def fit(rs,cols):
 c=np.array([float(r['C'])/1e17 for r in rs]);m=np.array([float(r['M']) for r in rs]);i=np.array([float(r['I'])/1.2e9 for r in rs]);n=np.array([float(r['N_star_validation_grid'])/1e6 for r in rs]);
 features={'C':np.log(c),'M':np.log(m),'I':np.log(i),'C/M':np.log(c/m)}
 x=np.column_stack([np.ones(len(rs))]+[features[k] for k in cols]); y=np.log(n)
 b=np.linalg.lstsq(x,y,rcond=None)[0];pred=x@b;groups=np.array([r['C'] for r in rs]);cv=[]
 for g in sorted(set(groups)):
  tr=groups!=g;te=~tr;bb=np.linalg.lstsq(x[tr],y[tr],rcond=None)[0];cv.extend((x[te]@bb-y[te]).tolist())
 return {'n':len(rs),'A_million':float(np.exp(b[0])),'exponents':dict(zip(cols,map(float,b[1:]))),'log_rmse':float(np.sqrt(np.mean((pred-y)**2))),'group_C_cv_log_rmse':float(np.sqrt(np.mean(np.array(cv)**2))),'R2_log':float(1-np.sum((pred-y)**2)/np.sum((y-y.mean())**2))},np.exp(pred)
results={};primary=[r for r in rows if r['pool']=='matched' and r['method']=='weighted_greedy']
for pool in ['matched','native']:
 for method in ['weighted_greedy','paper_converged','paper30']:
  rs=[r for r in rows if r['pool']==pool and r['method']==method]
  if not rs:continue
  result={}
  for name,cols in [('per_trajectory',['C/M']),('CM',['C','M']),('CMI',['C','M','I'])]:result[name]=fit(rs,cols)[0]
  interior=[r for r in rs if r['boundary']=='False']
  result['interior_CMI']=fit(interior,['C','M','I'])[0]
  results[f'{pool}/{method}']=result
main,pred=fit(primary,['C','M','I'])
fig,axs=plt.subplots(1,2,figsize=(11,4.3))
for M,marker in [(1,'o'),(2,'s'),(4,'^')]:
 for I,col in [(6e8,'#2878b5'),(1.2e9,'#ed8b23'),(2.4e9,'#3a923a')]:
  rs=sorted([r for r in primary if int(r['M'])==M and float(r['I'])==I],key=lambda r:float(r['C']))
  x=[float(r['C'])/1e17 for r in rs];y=[float(r['N_star_validation_grid'])/1e6 for r in rs]
  axs[0].plot(x,y,marker=marker,color=col,label=f'M={M}, I={I/1e9:g}')
  for a,b,r in zip(x,y,rs):
   if r['boundary']=='True':axs[0].scatter(a,b,s=130,facecolors='none',edgecolors='black')
axs[0].set(xscale='log',yscale='log',xlabel='C / 1e17 FLOPs',ylabel='Grid optimal N (millions)');axs[0].legend(fontsize=6,ncol=3)
y=np.array([float(r['N_star_validation_grid'])/1e6 for r in primary]);axs[1].scatter(y,pred);axs[1].plot([12,110],[12,110],'k--');axs[1].set(xscale='log',yscale='log',xlabel='Observed grid optimal N (M)',ylabel='Fitted N (M)')
fig.tight_layout();fig.savefig(OUT/'optimal_n_fit.png',dpi=180);fig.savefig(OUT/'optimal_n_fit.pdf')
report={'sources_sha256':sources,'primary_points':len(primary),'primary_boundary_points':sum(r['boundary']=='True' for r in primary),'fits':results,'notes':['U fixed at 20M; cannot estimate U exponent.','Discrete optima are descriptive responses, not independent repeated observations.','C-group CV leaves out all M/I at a training budget; extrapolation diagnostic only.','Boundary fits are sensitivity checks, not censored regression. Lower-bound optima may lie below tested N.','No seed variance or continuous optimum claim. High-C experiment has a different N grid and lacks M4.']}
(OUT/'fit_results.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
