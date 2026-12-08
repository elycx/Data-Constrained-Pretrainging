"""Strict single baseline, separate ensemble terms, explicit U dependence and blocked CV."""
import csv,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'reproduction/analysis'))
from fit_separate_ensemble_terms import gain_value as old_gain
OUT=ROOT/'reproduction/outputs/u3040_law/report'
BASE_NAMES=['E','A','alpha','B','beta','P','delta','kappa','overfit_U_exponent']
GAIN_NAMES=['D','snapshot_N_exponent','snapshot_R_exponent','zeta','F','deep_N_exponent','deep_R_exponent','mu','eta_M','R_gate_shift','snapshot_U_exponent','deep_U_exponent']
def read(name):
 rows=list(csv.DictReader((OUT/f'{name}.csv').open()))
 for r in rows:
  for k,v in r.items():
   if k in ['U','C','M','N','B','k','n_pool']:r[k]=int(v)
   elif k not in ['audit_path','run_id','path']:r[k]=float(v)
 return rows
def inputs(rows):return np.array([[r['N']/3e7,r['R']/16,r.get('M',1),r.get('k',1),r.get('C',r['B'])/1e17,r['U']/2e7] for r in rows])
def base_value(x,p):
 n,r,_,_,_,u=x.T;E,A,a,B,b,P,d,kap,eta=p
 return E+A*n**-a+B*(u*r)**-b+P*((16*r-1)/15)**d*n**kap*u**-eta
def gain_value(x,p):
 parts=old_gain(x[:,:5],p[:10],{'mode':'separate','gate':True},parts=True);u=x[:,5]
 return parts['snapshot']*u**(-p[10])+parts['deep']*u**(-p[11])
def optimize(fun,initial,lo,hi,starts=5,seed=917):
 rng=np.random.default_rng(seed);results=[];initial=np.asarray(initial,float);lo=np.asarray(lo,float);hi=np.asarray(hi,float)
 for i in range(starts):
  v=initial.copy()
  if i:v+=rng.normal(0,.18,len(v))*np.maximum(abs(v),.15)
  v=np.clip(v,lo+1e-8,hi-1e-8)
  s=least_squares(fun,v,bounds=(lo,hi),x_scale='jac',max_nfev=2200,ftol=1e-10,xtol=1e-10,gtol=1e-9);results.append(s)
 best=min(results,key=lambda s:s.cost)
 return best.x,dict(success=bool(best.success),cost=float(best.cost),condition=float(np.linalg.cond(best.jac)),active_mask=best.active_mask.tolist(),starts=starts,near_optimal_starts=int(sum(s.cost<=best.cost*1.001+1e-12 for s in results)))
def fit_base(rows,starts):
 x=inputs(rows);y=np.array([r['single_val'] for r in rows]);w=np.array([r['B']/1e17 for r in rows]);w/=w.mean()
 def residual(p):
  z=np.log(np.maximum(base_value(x,p),1e-8))-np.log(y);a=abs(z);h=np.where(a<=.001,.5*z*z,.001*(a-.0005));return np.sign(z)*np.sqrt(2*w*h)
 p,d=optimize(residual,[3.88,.33,.5,.19,.95,.00044,.27,2.5,.5],[0,0,.01,0,.01,0,0,0,0],[5,5,2,5,2,5,3,3,8],starts)
 d['parameters']=dict(zip(BASE_NAMES,map(float,p)));return p,d
def fit_gain(rows,amps,starts):
 rows=[r for r in rows if r['k']>1];x=inputs(rows);y=np.array([r['averaging_gain'] for r in rows]);keys=[(r['U'],r['C'],r['M'],r['N']) for r in rows];counts={k:keys.count(k) for k in set(keys)};w=np.array([1/counts[k] for k in keys]);w/=w.mean();sw=np.sqrt(w)
 initial=np.array([.23,-.09,.25,1.19,.29,.095,.43,1.09,0,.92,0,0]);free=[i for i in range(12) if i!=8 and (amps or i<10)]
 low=np.array([0,-1.5,-1.5,.05,0,-1.5,-1.5,.2,-1,0,-3,-3]);high=np.array([1,1.5,.99,3,1,1.5,.99,3,1,4,3,3])
 def unpack(v):p=initial.copy();p[free]=v;return p
 v,d=optimize(lambda v:(gain_value(x,unpack(v))-y)*sw,initial[free],low[free],high[free],starts)
 p=unpack(v);d['parameters']=dict(zip(GAIN_NAMES,map(float,p)));d['free_parameters']=[GAIN_NAMES[j] for j in free];return p,d
def fit_selection(cfgs):
 a=np.array([1-1/r['M'] for r in cfgs]);y=np.array([r['selection_val_gain'] for r in cfgs]);return float(a@y/max(a@a,1e-20))
def recipe(r):return r['U'],r['N'],r['B']
def cfg(r):return r['U'],r['C'],r['M'],r['N']
def fit(points,bases,cfgs,amps,starts):
 keys={recipe(r) for r in points};bb=[r for r in bases if recipe(r) in keys];ck={cfg(r) for r in points};cc=[r for r in cfgs if cfg(r) in ck]
 bp,bd=fit_base(bb,starts);gp,gd=fit_gain(points,amps,starts);H=fit_selection(cc)
 return (bp,gp,H),dict(base=bd,gain=gd,selection_H=H,base_recipes=len(bb),configurations=len(cc))
def predict(rows,params):
 bp,gp,H=params;x=inputs(rows);return base_value(x,bp)-H*(1-1/x[:,2])-gain_value(x,gp)
def metrics(actual,pred):
 a=np.array(actual);p=np.array(pred);e=p-a
 return dict(n=len(a),RMSE=float(np.sqrt(np.mean(e*e))),MAE=float(np.mean(abs(e))),max_abs=float(max(abs(e))),bias=float(e.mean()),R2=float(1-np.sum(e*e)/max(np.sum((a-a.mean())**2),1e-20)))
def group(r,split):
 if split in ['U','C','N']:return str(r[split])
 if split=='U_B':return str((r['U'],r['B']))
 return str(int(hashlib.sha256(str(recipe(r)).encode()).hexdigest()[:8],16)%5)
def write(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ranking(rows,pred):
 # Match predictions to ACTUALLY executed mixtures, not hypothetical full-budget k.
 mapping={(r['U'],r['C'],r['M'],r['N'],r['k']):v for r,v in zip(rows,pred)};budget=list(csv.DictReader((OUT/'comparison.csv').open()));result=[]
 for key in sorted(set((int(r['U']),int(r['C']),int(r['I'])) for r in budget)):
  e=[r for r in budget if (int(r['U']),int(r['C']),int(r['I']))==key and r['feasible']=='True'];available=[r for r in e if tuple(int(r[k]) for k in ['U','C','M','N','k']) in mapping]
  if not available:continue
  chosen=min(available,key=lambda r:mapping[tuple(int(r[k]) for k in ['U','C','M','N','k'])]);oracle=min(e,key=lambda r:float(r['validation_nll']));result.append(dict(U=key[0],C=key[1],I=key[2],predicted_N=int(chosen['N']),predicted_M=int(chosen['M']),predicted_k=int(chosen['k']),regret=float(chosen['validation_nll'])-float(oracle['validation_nll']),oracle_N=int(oracle['N']),oracle_M=int(oracle['M'])))
 return dict(n=len(result),joint_hit=sum(r['predicted_N']==r['oracle_N'] and r['predicted_M']==r['oracle_M'] for r in result),mean_regret=float(np.mean([r['regret'] for r in result])),max_regret=float(max(r['regret'] for r in result))),result
def main():
 start=time.monotonic();points=read('validation_points');bases=read('single_seed0_recipes');cfgs=read('configurations');y=np.array([r['validation_nll'] for r in points]);summary={};cvrows=[]
 for amps in [False,True]:
  name='shared_gate_Uamps' if amps else 'shared_gate_U0';params,d=fit(points,bases,cfgs,amps,16);entry=dict(fit=d,train=metrics(y,predict(points,params)),cv={})
  for split in ['U','C','N','U_B','recipe5']:
   gg=[group(r,split) for r in points];pred=np.empty(len(points));folds=[]
   for held in sorted(set(gg)):
    tr=[r for r,g in zip(points,gg) if g!=held];indices=[i for i,g in enumerate(gg) if g==held];te=[points[i] for i in indices];pp,dd=fit(tr,bases,cfgs,amps,4);pred[indices]=predict(te,pp);folds.append(dict(held=held,metrics=metrics(y[indices],pred[indices]),diagnostics=dd))
   rank,rr=ranking(points,pred);entry['cv'][split]=dict(metrics=metrics(y,pred),folds=folds,ranking=rank);write(OUT/f'ranking_{name}_{split}.csv',rr)
   for r,v in zip(points,pred):cvrows.append(dict(model=name,split=split,U=r['U'],C=r['C'],N=r['N'],M=r['M'],k=r['k'],actual=r['validation_nll'],predicted=float(v)))
   print('CV',name,split,entry['cv'][split]['metrics'],rank,flush=True)
  summary[name]=entry; (OUT/f'fit_{name}.json').write_text(json.dumps(entry,indent=2)+'\n')
 write(OUT/'cv_predictions.csv',cvrows)
 # Old U20 law evaluated unchanged on new data is a U-blind diagnostic, not U extrapolation.
 from predict_separate_ensemble import predict_loss
 new=[r for r in points if r['U']!=20000000];oldpred=[predict_loss(r['N'],r['R'],r['M'],r['k']) for r in new]
 result=dict(models=summary,old_U_blind_diagnostic=metrics([r['validation_nll'] for r in new],oldpred),seconds=time.monotonic()-start,job=os.getenv('SLURM_JOB_ID'),normalization=dict(n='N/30M',r='R/16',u='U/20M'),equations=dict(base='E+A*n^-alpha+B*(u*r)^-beta+P*((R-1)/15)^delta*n^kappa*u^-eta',ensemble='H*(1-1/M) + r/(r+s)*[D*n^-ns*r^-rs*u^-es*(1-k^-zeta)+F*n^-nd*r^-rd*u^-ed*(1-1/M)^mu*(1-1/k)]'),caveats=['Freeze strict k=M=1 seed0 baseline before fitting ensemble corrections in every fold.','C folds may share recipes; U_B and recipe5 remove identical trajectory recipe reuse.','Only three nested U levels; U exponents are exploratory and poorly separated from N/R coverage.','Configuration grid sparse; ranking only over measured configurations and mixtures.','Model comparison CV is exploratory; both forms reported, no claim of independent model-selection test.'])
 (OUT/'law_summary.json').write_text(json.dumps(result,indent=2)+'\n');plots(cvrows)
 lines=['U30/40M follow-up law analysis','',f'New data and measured optima: {OUT}/optima.csv','', 'All errors below are NLL RMSE; C folds can share training recipes.','']
 for name,e in summary.items():
  lines.append(f'{name}: train={e["train"]["RMSE"]:.6f}; '+', '.join(f'{s}={v["metrics"]["RMSE"]:.6f}' for s,v in e['cv'].items()))
  lines.append('C holdout joint selection: '+json.dumps(e['cv']['C']['ranking']))
 lines+=['','Interpret parameter bounds and cross-U extrapolation cautiously; only U20/30/40M, nested data and one seed bundle.','Training/selection job completion must additionally be checked via Slurm accounting on head.'];(OUT/'analysis.txt').write_text('\n'.join(lines)+'\n')
 print('LAW_REPORT_COMPLETE',flush=True)
def plots(rows):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(2,3,figsize=(12,8))
 for i,name in enumerate(['shared_gate_U0','shared_gate_Uamps']):
  for j,split in enumerate(['U','C','recipe5']):
   rs=[r for r in rows if r['model']==name and r['split']==split];ax=axes[i,j]
   for U in [20000000,30000000,40000000]:
    rr=[r for r in rs if r['U']==U];ax.scatter([r['actual'] for r in rr],[r['predicted']-r['actual'] for r in rr],s=9,alpha=.5,label=f'U{U//1000000}M')
   ax.axhline(0,color='k',lw=.6);ax.set_title(f'{name}, held {split}');ax.set_xlabel('Observed validation NLL');ax.set_ylabel('Predicted - observed');ax.legend(fontsize=7)
 fig.tight_layout();fig.savefig(OUT/'law_cv_residuals.png',dpi=180);fig.savefig(OUT/'law_cv_residuals.pdf');plt.close(fig)
if __name__=='__main__':main()
