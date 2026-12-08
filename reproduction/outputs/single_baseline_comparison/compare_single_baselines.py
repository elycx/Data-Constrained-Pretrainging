"""Same-target comparison of paper Eq2 and bounded learning-curve shapes.
These targets are our calibration-selected single snapshots, not paper recipe scores.
"""
import csv,json,os,time
import numpy as np
from scipy.optimize import least_squares
from pathlib import Path
from fit_paper_snapshot_law import ROOT,metrics,write_csv
from fit_two_stage_law import base_value
OUT=ROOT/'reproduction/outputs/single_baseline_comparison'
def evaluate(x,p,shape,jac=False):
 if shape=='bounded':return base_value(x,p,'bounded',jac)
 ln=np.log(x[:,0]);lr=np.log(x[:,1]);lq=np.log((16*x[:,1]-1)/15);E,A,a,B,b,P,d,kap=p;na=np.exp(-a*ln);rb=np.exp(-b*lr);qb=np.exp(d*lq+kap*ln);value=E+A*na+B*rb+P*qb;J=np.column_stack([np.ones(len(x)),na,-A*na*ln,rb,-B*rb*lr,qb,P*qb*lq,P*qb*ln]);return (value,J) if jac else value
def fit(x,y,C,shape,objective,starts):
 names=['E','A','alpha','B','beta']+(['P','delta','kappa'] if shape=='paper' else []);lo=[0,0,.01,0,.01]+([0,0,0] if shape=='paper' else []);hi=[5,5,2,5,2]+([5,3,3] if shape=='paper' else []);init=np.array([4,.03,1,.03,1.2]) if shape=='bounded' else np.array([3.5,.3,.5,.3,.6,.05,.1,.16]);w=C/C.mean() if objective=='huber' else np.ones(len(y));sw=np.sqrt(w)
 def calc(p,jac=False):
  v,J=evaluate(x,p,shape,True)
  if objective=='nll':return J*sw[:,None] if jac else (v-y)*sw
  safe=np.maximum(v,1e-8);z=np.log(safe)-np.log(y);a=abs(z);d=.001;h=np.where(a<=d,.5*z*z,d*(a-.5*d));res=np.sign(z)*np.sqrt(np.maximum(2*w*h,0));f=np.where(a<=d,sw,w*d/np.maximum(abs(res),1e-20));return J*(f/safe*(v>1e-8))[:,None] if jac else res
 rng=np.random.default_rng(1801);sols=[]
 for j in range(starts):
  p0=init.copy()
  if j:
   p0[0]=rng.uniform(1.5,4);p0[[1,3]]=np.exp(rng.uniform(np.log(.01),np.log(.8),2));p0[[2,4]]=rng.uniform(.1,1.3,2)
   if shape=='bounded':p0[[1,3]]/=max(1,10.8-p0[0])
   else:p0[5]=rng.uniform(.001,.4);p0[6:8]=rng.uniform(.01,.7,2)
  sol=least_squares(lambda p:calc(p),p0,jac=lambda p:calc(p,True),bounds=(lo,hi),x_scale='jac',max_nfev=2200,ftol=1e-10,xtol=1e-10,gtol=1e-9);sols.append(sol)
 best=min(sols,key=lambda v:v.cost);return best.x,{'parameters':dict(zip(names,map(float,best.x))),'condition':float(np.linalg.cond(best.jac)),'active_bounds':dict(zip(names,map(int,best.active_mask))),'success':bool(best.success)}
def main():
 OUT.mkdir(exist_ok=True);rows=list(csv.DictReader((ROOT/'reproduction/outputs/law_diagnostics/single_baselines.csv').open()))
 for r in rows:
  for k in ['C','M','N','B']:r[k]=int(r[k])
  for k in ['R','baseline_val']:r[k]=float(r[k])
 result={};predictions=[]
 for cohort in ['all57','M1_only']:
  rs=[r for r in rows if cohort=='all57' or r['M']==1];x=np.array([[r['N']/3e7,r['R']/16,r['M'],1] for r in rs]);y=np.array([r['baseline_val'] for r in rs]);C=np.array([float(r['C']) for r in rs]);result[cohort]={}
  for shape in ['paper','bounded']:
   for objective in ['nll','huber']:
    name=shape+'_'+objective;p,d=fit(x,y,C,shape,objective,16);entry={'n':len(y),'train':metrics(y,evaluate(x,p,shape)),'diagnostics':d,'cv':{}}
    for split in ['C','N','B']:
     groups=np.array([r[split] for r in rs]);pred=np.empty_like(y);folds=[]
     for group in sorted(set(groups)):
      te=groups==group;pp,dd=fit(x[~te],y[~te],C[~te],shape,objective,5);pred[te]=evaluate(x[te],pp,shape);folds.append({'held_group':int(group),'n':int(te.sum()),'metrics':metrics(y[te],pred[te]),'diagnostics':dd})
     entry['cv'][split]={'metrics':metrics(y,pred),'folds':folds}
     for r,a,b in zip(rs,y,pred):predictions.append(dict(cohort=cohort,model=name,split=split,C=r['C'],M=r['M'],N=r['N'],R=r['R'],actual=float(a),predicted=float(b)))
    result[cohort][name]=entry;print(cohort,name,'train',entry['train']['RMSE'],'cv',{k:v['metrics']['RMSE'] for k,v in entry['cv'].items()},flush=True)
 write_csv(OUT/'predictions.csv',predictions);report={'slurm_job':os.getenv('SLURM_JOB_ID'),'target':'validation loss of calibration-selected best single snapshot in our candidate pool','normalization':{'n':'N/30M','r':'actual R/16','q':'(actual R-1)/15'},'results':result,'caveats':['Function-shape comparison on our data, not reproduction of the original paper fit or recipe scores.','all57 includes best-of-M single-snapshot selection; M1_only controls the number of trajectories but has only21 configurations.','Fixed U=20M, paper U exponents absorbed into coefficients.','Folds and candidate families are exploratory, not independent-seed or external test validation.']};(OUT/'comparison.json').write_text(json.dumps(report,indent=2));print('SINGLE_COMPARISON_COMPLETE',flush=True)
if __name__=='__main__':main()
