"""Anchor single-snapshot learning on cached single losses, then fit ensemble gains.
No held-out single baseline is passed to a predictive test; oracle diagnostics are labeled.
"""
import argparse,csv,json,os,time,math
import numpy as np
from scipy.optimize import least_squares
from fit_paper_snapshot_law import ROOT,load_rows,metrics,write_csv
from fit_law_alternatives import rows_inputs,groups,L0
OUT=ROOT/'reproduction/outputs/law_diagnostics'
def base_value(x,p,shape,jac=False):
 ln=np.log(x[:,0]);lr=np.log(x[:,1]);E,A,a,B,b=p;na=np.exp(-a*ln);rb=np.exp(-b*lr);h=A*na+B*rb
 if shape=='bounded':
  v=E+(L0-E)*h/(1+h);fac=(L0-E)/(1+h)**2;J=np.column_stack([1/(1+h),fac*na,-fac*A*na*ln,fac*rb,-fac*B*rb*lr])
 else:v=E+h;J=np.column_stack([np.ones(len(x)),na,-A*na*ln,rb,-B*rb*lr])
 return (v,J) if jac else v
def gain_value(x,p,gate,jac=False):
 n,r,M,k=x[:,0],x[:,1],x[:,2],x[:,3];ln=np.log(n);lr=np.log(r);lk=np.log(k);h=1-1/M;lh=np.log(np.maximum(h,1e-200));D,z,F,nu,rho,mu=p[:6];kb=np.exp(-z*lk);deepbasis=np.exp(-nu*ln-rho*lr+mu*lh)*(h>0)*(1-1/k);deep=F*deepbasis;snap=D*(1-kb);total=snap+deep
 J=np.column_stack([1-kb,D*kb*lk,deepbasis,-deep*ln,-deep*lr,deep*lh])
 if gate:
  s=p[6];g=r/(r+s);J=np.column_stack([J*g[:,None],-total*r/(r+s)**2]);total*=g
 return (total,J) if jac else total
def fit_part(x,y,part,shape,gate,weights=None,starts=16,seed=381,objective='nll'):
 if part=='base':
  lo=[0,0,.01,0,.01];hi=[5,5,2,5,2];p0=np.array([4,.03,1,.03,1.2]) if shape=='bounded' else np.array([4,.2,1,.2,1]);fn=lambda xx,p,jac=False:base_value(xx,p,shape,jac);names=['E','A','alpha','B','beta']
 else:
  lo=[0,.01,0,-.5,-.5,.2]+([0] if gate else []);hi=[1,2,1,1.5,.99 if gate else 1.5,3]+([4] if gate else []);p0=np.array([.15,1,.2,.1,.3,1.3]+([.2] if gate else []));fn=lambda xx,p,jac=False:gain_value(xx,p,gate,jac);names=['D','zeta','F','nu','rho','mu']+(['gain_R_shift_in_units16'] if gate else [])
 sw=np.sqrt(np.ones(len(y)) if weights is None else weights)
 def residual(p,needjac=False):
  pred,J=fn(x,p,True)
  if objective=='huber':
   safe=np.maximum(pred,1e-8);err=np.log(safe)-np.log(y);ab=np.abs(err);d=.001;w=sw**2;H=np.where(ab<=d,.5*err**2,d*(ab-.5*d));res=np.sign(err)*np.sqrt(np.maximum(2*w*H,0));fac=np.where(ab<=d,sw,w*d/np.maximum(abs(res),1e-20));JJ=J*(fac/safe*(pred>1e-8))[:,None]
   return JJ if needjac else res
  return J*sw[:,None] if needjac else (pred-y)*sw
 rng=np.random.default_rng(seed);sols=[]
 for j in range(starts):
  init=p0.copy()
  if j:
   if part=='base':
    init[0]=rng.uniform(2.5,4.1);init[[1,3]]=np.exp(rng.uniform(np.log(.02),np.log(.7),2));init[[2,4]]=rng.uniform(.2,1.5,2)
    if shape=='bounded':init[[1,3]]/=(L0-init[0])
   else:
    init[[0,2]]=np.exp(rng.uniform(np.log(.02),np.log(.5),2));init[1]=rng.uniform(.2,1.5);init[3:5]=rng.uniform(-.2,.7,2);init[5]=rng.uniform(.5,1.8)
    if gate:init[6]=rng.uniform(.02,.8)
  sol=least_squares(lambda p:residual(p),np.clip(init,np.array(lo)+1e-10,np.array(hi)-1e-10),jac=lambda p:residual(p,True),bounds=(lo,hi),max_nfev=2000,x_scale='jac',ftol=1e-10,xtol=1e-10,gtol=1e-9);sols.append(sol)
 best=min(sols,key=lambda s:s.cost);return best.x,{'parameters':dict(zip(names,map(float,best.x))),'condition':float(np.linalg.cond(best.jac)),'active_bounds':dict(zip(names,map(int,best.active_mask))),'success':bool(best.success),'starts':starts,'near_optimal_starts':int(sum(s.cost<=best.cost*1.001+1e-12 for s in sols))}
def main():
 a=argparse.ArgumentParser();a.add_argument('--shape',choices=['power','bounded'],required=True);a.add_argument('--gate',type=int,choices=[0,1],required=True);a.add_argument('--base-huber',action='store_true');v=a.parse_args();shape=v.shape;gate=bool(v.gate);name=f'two_stage_{shape}_{"gate" if gate else "plain"}'+('_basehuber' if v.base_huber else '');start=time.monotonic()
 _,rows=load_rows();x=rows_inputs(rows);y=np.array([r['validation_nll'] for r in rows]);bs=list(csv.DictReader((OUT/'single_baselines.csv').open()));bd={}
 for r in bs:
  for k in ['C','M','N','B']:r[k]=int(r[k])
  for k in ['R','baseline_val']:r[k]=float(r[k])
  bd[(r['C'],r['M'],r['N'])]=r
 cfg=[(r['C'],r['M'],r['N']) for r in rows];gain=np.array([bd[c]['baseline_val']-r['validation_nll'] for c,r in zip(cfg,rows)])
 def training(train,starts):
  config=sorted(set(c for c,t in zip(cfg,train) if t));bb=[bd[c] for c in config];bx=np.array([[r['N']/3e7,r['R']/16,r['M'],1] for r in bb]);by=np.array([r['baseline_val'] for r in bb]);pb,db=fit_part(bx,by,'base',shape,gate,starts=starts)
  counts={c:sum(cc==c and tt for cc,tt in zip(cfg,train)) for c in config};w=np.array([1/counts[c] for c,t in zip(cfg,train) if t]);w/=w.mean();pg,dg=fit_part(x[train],gain[train],'gain',shape,gate,weights=w,starts=starts)
  if v.base_huber:
   augmented_y=y[train]+gain_value(x[train],pg,gate);ww=x[train,4]/x[train,4].mean();pb,db=fit_part(x[train],augmented_y,'base',shape,gate,weights=ww,starts=starts,objective='huber')
  return pb,pg,db,dg
 pb,pg,db,dg=training(np.ones(len(rows),dtype=bool),20);pred=base_value(x,pb,shape)-gain_value(x,pg,gate)
 # Check both independently implemented analytic Jacobians.
 maxerr=0.
 for p,fn in [(pb,lambda z:base_value(x,z,shape,True)),(pg,lambda z:gain_value(x,z,gate,True))]:
  _,J=fn(p)
  for j in range(len(p)):
   aa=p.copy();bb=p.copy();aa[j]+=1e-6;bb[j]-=1e-6;num=(fn(aa)[0]-fn(bb)[0])/2e-6;maxerr=max(maxerr,float(np.max(abs(num-J[:,j]))))
 assert maxerr<1e-6,maxerr
 report={'name':name,'specification':{'shape':shape,'two_stage':True,'gain_gate':gate,'base_objective':'augmented ensemble target log-Huber weighted C' if v.base_huber else 'single baseline NLL','extra_training_targets':'57 cached best-single calibration-selected validation losses, training-fold configurations only'},'base':db,'gain':dg,'train':metrics(y,pred),'cv':{},'gradient_check_max_error':maxerr,'n':len(rows),'slurm_job':os.getenv('SLURM_JOB_ID')};predictions=[]
 for split in ['C','N','B','config5']:
  gg=groups(rows,split);cv=np.empty_like(y);base_errors=np.empty_like(y);gain_errors=np.empty_like(y);folds=[]
  for group in sorted(set(gg)):
   test=gg==group;pp,qq,d1,d2=training(~test,5);bp=base_value(x[test],pp,shape);gp=gain_value(x[test],qq,gate);cv[test]=bp-gp;base_errors[test]=bp-np.array([bd[c]['baseline_val'] for c,t in zip(cfg,test) if t]);gain_errors[test]=gp-gain[test]
   folds.append({'held_group':int(group),'metrics':metrics(y[test],cv[test]),'base':d1,'gain':d2})
  report['cv'][split]={'metrics':metrics(y,cv),'baseline_error_RMSE':float(np.sqrt(np.mean(base_errors**2))),'gain_error_RMSE':float(np.sqrt(np.mean(gain_errors**2))),'folds':folds}
  for j,(r,actual,estimated) in enumerate(zip(rows,y,cv)):predictions.append(dict(model=name,split=split,C=r['C'],M=r['M'],N=r['N'],k=r['k'],R=r['R'],B=r['C']//r['M'],actual=float(actual),predicted=float(estimated),base_error=float(base_errors[j]),gain_error=float(gain_errors[j])))
  print('CV',name,split,json.dumps(report['cv'][split]['metrics']),flush=True)
 report['seconds']=time.monotonic()-start;write_csv(OUT/f'cv_{name}.csv',predictions);(OUT/f'fit_{name}.json').write_text(json.dumps(report,indent=2));print('MODEL_COMPLETE',name,json.dumps({'train':report['train'],'base':db,'gain':dg}),flush=True)
if __name__=='__main__':main()
