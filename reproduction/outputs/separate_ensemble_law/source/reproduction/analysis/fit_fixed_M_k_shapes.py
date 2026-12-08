"""Observe fixed N,R,M curves before imposing a shared k/M law."""
import csv,json,os
import numpy as np
from scipy.optimize import least_squares
from fit_paper_snapshot_law import ROOT,write_csv
OUT=ROOT/'reproduction/outputs/separate_ensemble_law'
FORMS=['power','exponential','rational','variance','log']
def predict(k,p,form):
 if form=='power':return p[0]*(1-k**(-p[1]))
 if form=='exponential':return p[0]*(-np.expm1(-(k-1)/p[1]))
 if form=='rational':return p[0]*(k-1)/(k-1+p[1])
 if form=='variance':return p[0]*(1-1/k)
 return p[0]*np.log(k)
def fit(k,y,form):
 if form in ['variance','log']:
  f=predict(k,[1],form);a=max(0,float(f@y/max(f@f,1e-20)));return np.array([a])
 hi=[2,5 if form=='power' else 300];lo=[0,.03];starts=[[max(y.max()*1.1,.001),v] for v in ([.5,1,2] if form=='power' else [.5,2,10])];sol=[]
 for p in starts:sol.append(least_squares(lambda p:predict(k,p,form)-y,p,bounds=(lo,hi),max_nfev=1000,ftol=1e-11,xtol=1e-11,gtol=1e-10))
 return min(sol,key=lambda v:v.cost).x
def main():
 rows=list(csv.DictReader((OUT/'dense_k_calibration.csv').open()));groups={}
 for r in rows:
  key=tuple(int(r[k]) for k in ['C','M','N']);k=int(r['k']);gain=float(r['calibration_gain']);groups.setdefault(key,{})[k]=max(gain,groups.get(key,{}).get(k,-np.inf))
 records=[];aggregate={}
 for (C,M,N),points in sorted(groups.items()):
  kk=np.array(sorted(points),float);yy=np.array([points[int(k)] for k in kk]);
  if len(kk)<4:continue
  for form in FORMS:
   p=fit(kk,yy,form);r=dict(C=C,M=M,N=N,form=form,n_k=len(kk),max_k=int(kk.max()),parameters=json.dumps(p.tolist()),train_RMSE=float(np.sqrt(np.mean((predict(kk,p,form)-yy)**2))),tail_RMSE=None)
   if len(kk)>=7:
    count=max(4,int(np.ceil(.6*len(kk))));pp=fit(kk[:count],yy[:count],form);r['tail_RMSE']=float(np.sqrt(np.mean((predict(kk[count:],pp,form)-yy[count:])**2)));r['tail_parameters']=json.dumps(pp.tolist());r['train_max_k']=int(kk[count-1])
   records.append(r)
 for form in FORMS:
  a=[r for r in records if r['form']==form];test=[r['tail_RMSE'] for r in a if r['tail_RMSE'] is not None];aggregate[form]={'curves':len(a),'curve_balanced_train_RMSE':float(np.sqrt(np.mean([r['train_RMSE']**2 for r in a]))),'tail_test_curves':len(test),'curve_balanced_tail_RMSE':float(np.sqrt(np.mean(np.array(test)**2)))}
 byM={}
 for M in [1,2,4]:
  a=[r for r in records if r['form']=='power' and r['M']==M];byM[M]={'curves':len(a),'median_power_exponent':float(np.median([json.loads(r['parameters'])[1] for r in a])),'power_exponent_range':[min(json.loads(r['parameters'])[1] for r in a),max(json.loads(r['parameters'])[1] for r in a)]}
 write_csv(OUT/'fixed_curve_shape_fits.csv',records);(OUT/'shape_summary.json').write_text(json.dumps({'slurm_job':os.getenv('SLURM_JOB_ID'),'aggregate':aggregate,'by_M':byM,'notes':['Dense calibration curves, not independent validation.','Tail test fits first60% of observed k values and predicts remaining40%, only curves with at least7 distinct actual k.','Balanced over curves, not over all path points.','Short curves do not identify the asymptote; exponent variation can reflect candidate coverage.']},indent=2));print(json.dumps(aggregate,indent=2),flush=True);print('BY_M',json.dumps(byM),flush=True)
if __name__=='__main__':main()
