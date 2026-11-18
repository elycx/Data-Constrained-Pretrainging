"""Diagnose short-recipe curvature and hidden ensemble diversity, not just add powers."""
import argparse,csv,json,os,time,math
import numpy as np
from scipy.optimize import least_squares
from fit_paper_snapshot_law import ROOT,load_rows,write_csv,metrics
OUT=ROOT/'reproduction/outputs/law_diagnostics';L0=math.log(50304)
SPECS={}
for shape in ['power','shifted','softplus','bounded','interaction']:
 for objective in ['nll','huber']:SPECS[f'{shape}_{objective}']={'shape':shape,'objective':objective,'oracle':False}

for shape in ['power','bounded']:
 for objective in ['nll','huber']:SPECS[f'gain_{shape}_{objective}']={'shape':shape,'objective':objective,'oracle':False,'gain_gate':True}
SPECS['shifted_nll_wide']={'shape':'shifted','objective':'nll','oracle':False,'wide_beta':True}
SPECS['softplus_nll_wide']={'shape':'softplus','objective':'nll','oracle':False,'wide_beta':True}
SPECS.update(oracle_power_huber={'shape':'power','objective':'huber','oracle':True},oracle_bounded_huber={'shape':'bounded','objective':'huber','oracle':True},quadratic_nll={'shape':'quadratic','objective':'nll','oracle':False})
NAMES=['E','A','alpha','B','beta','F','nu','rho','mu','D','zeta']
LOW=np.array([0,0,.01,0,.01,0,-.5,-.5,.2,0,.01])
HIGH=np.array([4.5,5,2,5,2,1,1.5,1.5,3,1,2])
def rows_inputs(rows):
 extra={(int(r['C']),int(r['M']),int(r['N']),int(r['k'])):r for r in csv.DictReader((OUT/'enriched_points.csv').open())}
 return np.array([[r['N']/3e7,r['R']/16,r['M'],r['k'],r['C']/1e17,r['n_pool'],max(1,float(extra[(r['C'],r['M'],r['N'],r['k'])]['effective_M'])),max(1,float(extra[(r['C'],r['M'],r['N'],r['k'])]['effective_k']))] for r in rows])
def quadratic_design(x):
 xx=np.column_stack([np.log(x[:,4]),np.log(x[:,2]),np.log(x[:,3]/4),np.log(x[:,0])]);cols=[np.ones(len(x))]+[xx[:,j] for j in range(4)];names=['intercept','log_c','log_m','log_k4','log_n30']
 for j in range(4):
  for k in range(j,4):cols.append(xx[:,j]*xx[:,k]);names.append(f'{names[j+1]}*{names[k+1]}')
 return np.column_stack(cols),names
def evaluate(x,p,spec,jac=False):
 if spec['shape']=='quadratic':return quadratic_design(x)[0]@p
 n,r,M,k,c,K,meff,keff=x.T
 if spec['oracle']:M=meff;k=keff
 ln=np.log(n);lr=np.log(r);lk=np.log(k);h=1-1/M;lh=np.log(np.maximum(h,1e-200));gate=1-1/k
 E,A,a,B,b,F,nu,rho,mu,D,z=p[:11];na=np.exp(-a*ln);rb=np.exp(-b*lr);cap=A*na
 J=np.zeros((len(x),len(p)))
 if spec['shape']=='bounded':
  hh=cap+B*rb;scale=(L0-E)/(1+hh)**2;base=E+(L0-E)*hh/(1+hh)
  J[:,0]=1/(1+hh);J[:,1]=scale*na;J[:,2]=-scale*cap*ln;J[:,3]=scale*rb;J[:,4]=-scale*B*rb*lr
 else:
  J[:,0]=1;J[:,1]=na;J[:,2]=-cap*ln
  if spec['shape']=='shifted':
   s=p[11];lrs=np.log(r+s);basis=np.exp(-b*lrs);train=B*basis;J[:,3]=basis;J[:,4]=-train*lrs;J[:,11]=-b*train/(r+s)
  elif spec['shape']=='softplus':
   basis=np.logaddexp(0,-b*lr);train=B*basis;J[:,3]=basis;J[:,4]=-B*lr/(1+np.exp(b*lr))
  elif spec['shape']=='interaction':
   eta=p[11];basis=np.exp(-b*lr+eta*ln);train=B*basis;J[:,3]=basis;J[:,4]=-train*lr;J[:,11]=train*ln
  else:train=B*rb;J[:,3]=rb;J[:,4]=-train*lr
  base=E+cap+train
 gb=np.exp(-nu*ln-rho*lr+mu*lh)*(h>0)*gate;gain=F*gb;kb=np.exp(-z*lk);finite=D*kb
 if spec.get('gain_gate'):
  shift=p[11];g=r/(r+shift);snapshot_gain=D*(1-kb);totalgain=gain+snapshot_gain
  value=base-g*totalgain
  J[:,5]=-gb*g;J[:,6]=gain*ln*g;J[:,7]=gain*lr*g;J[:,8]=-gain*lh*g;J[:,9]=-(1-kb)*g;J[:,10]=-D*kb*lk*g;J[:,11]=totalgain*r/(r+shift)**2
  return (value,J) if jac else value
 value=base-gain+finite
 J[:,5]=-gb;J[:,6]=gain*ln;J[:,7]=gain*lr;J[:,8]=-gain*lh;J[:,9]=kb;J[:,10]=-finite*lk
 return (value,J) if jac else value

def fit(x,y,spec,starts=16,seed=41):
 if spec['shape']=='quadratic':
  X,names=quadratic_design(x);p=np.linalg.lstsq(X,y,rcond=None)[0];return p,{'parameter_names':names,'success':True,'jacobian_condition':float(np.linalg.cond(X)),'active_bounds':{},'starts':1}
 names=NAMES.copy();lo=LOW.copy();hi=HIGH.copy();base=np.array([3.883,.1975,.916,.179,1.057,.191,.136,.292,1.332,.145,1.016])
 if spec.get('wide_beta'):hi[4]=4
 if spec['shape']=='bounded':base[[1,3]]/=(L0-base[0])
 if spec.get('gain_gate'):
  base[0]+=.145;names+=['gain_R_shift_in_units16'];lo=np.append(lo,0);hi=np.append(hi,4);hi[7]=.99;base=np.append(base,.15)
 if spec['shape']=='softplus':base[3]=.35
 if spec['shape']=='shifted':names+=['R_shift_in_units16'];lo=np.append(lo,0);hi=np.append(hi,4);base=np.append(base,.15)
 if spec['shape']=='interaction':names+=['training_N_exponent'];lo=np.append(lo,-1.5);hi=np.append(hi,1.5);base=np.append(base,0.)
 w=x[:,4]/x[:,4].mean() if spec['objective']=='huber' else np.ones(len(x));sw=np.sqrt(w);ly=np.log(y);d=.001
 def calc(p,needjac=False):
  pred,J=evaluate(x,p,spec,True)
  if spec['objective']=='nll':res=(pred-y)*sw;JJ=J*sw[:,None]
  else:
   safe=np.maximum(pred,1e-8);e=np.log(safe)-ly;ae=np.abs(e);H=np.where(ae<=d,.5*e*e,d*(ae-.5*d));res=np.sign(e)*np.sqrt(np.maximum(2*w*H,0));fac=np.where(ae<=d,sw,w*d/np.maximum(abs(res),1e-20));JJ=J*(fac/safe*(pred>1e-8))[:,None]
  penalty=100*np.minimum(pred-.05,0);Jp=100*J*(pred<.05)[:,None]
  return np.vstack([JJ,Jp]) if needjac else np.r_[res,penalty]
 rng=np.random.default_rng(seed);solutions=[]
 for j in range(starts):
  p0=base.copy()
  if j:
   p0[0]=rng.uniform(2.5,4);p0[[1,3,5,9]]=np.exp(rng.uniform(np.log(.02),np.log(.6),4));p0[[2,4,10]]=rng.uniform(.2,1.5,3);p0[[6,7]]=rng.uniform(-.2,.7,2);p0[8]=rng.uniform(.5,1.8)
   if spec['shape']=='bounded':p0[[1,3]]/=(L0-p0[0])
   if spec['shape']=='shifted':p0[11]=rng.uniform(.02,.8)
   if spec.get('gain_gate'):p0[11]=rng.uniform(.02,.8)
   if spec['shape']=='interaction':p0[11]=rng.uniform(-.5,.5)
  sol=least_squares(calc,np.clip(p0,lo+1e-10,hi-1e-10),jac=lambda p:calc(p,True),bounds=(lo,hi),max_nfev=1800,ftol=1e-10,xtol=1e-10,gtol=1e-9,x_scale='jac');solutions.append(sol)
 best=min(solutions,key=lambda s:s.cost)
 return best.x,{'parameter_names':names,'success':bool(best.success),'jacobian_condition':float(np.linalg.cond(best.jac)),'active_bounds':dict(zip(names,map(int,best.active_mask))),'nfev':int(best.nfev),'starts':starts,'near_optimal_starts':int(sum(v.cost<=best.cost*1.001+1e-12 for v in solutions)),'all_start_costs':sorted(float(v.cost) for v in solutions),'bounds':dict(zip(names,[[float(a),float(b)] for a,b in zip(lo,hi)]))}
def groups(rows,split):
 if split=='B':return np.array([r['C']//r['M'] for r in rows])
 if split!='config5':return np.array([r[split] for r in rows])
 cfg=sorted(set((r['C'],r['M'],r['N']) for r in rows));perm=np.random.default_rng(73).permutation(len(cfg));mp={cfg[v]:j%5 for j,v in enumerate(perm)};return np.array([mp[(r['C'],r['M'],r['N'])] for r in rows])
def main():
 a=argparse.ArgumentParser();a.add_argument('--model',choices=list(SPECS),required=True);args=a.parse_args();name=args.model;spec=SPECS[name];OUT.mkdir(exist_ok=True)
 _,rows=load_rows();x=rows_inputs(rows);y=np.array([r['validation_nll'] for r in rows]);start=time.monotonic()
 # Independently check derivatives for every new functional shape.
 if spec['shape']!='quadratic':
  p=np.array([3.7,.3,.5,.3,.7,.15,.2,.3,1.2,.12,.8]+([.2] if spec['shape'] in ['shifted','interaction'] or spec.get('gain_gate') else []));v,J=evaluate(x,p,spec,True);maxerr=0.
  for j in range(len(p)):
   pa=p.copy();pb=p.copy();pa[j]+=1e-6;pb[j]-=1e-6;num=(evaluate(x,pa,spec)-evaluate(x,pb,spec))/2e-6;maxerr=max(maxerr,float(np.max(abs(num-J[:,j]))))
  assert maxerr<1e-6,maxerr
 else:maxerr=0.
 p,diag=fit(x,y,spec);pred=evaluate(x,p,spec);report={'name':name,'specification':spec,'parameters':dict(zip(diag['parameter_names'],map(float,p))),'diagnostics':diag,'train':metrics(y,pred),'cv':{},'gradient_check_max_error':maxerr,'slurm_job':os.getenv('SLURM_JOB_ID'),'n':len(y)};predictions=[]
 for split in ['C','N','B','config5']:
  gg=groups(rows,split);cv=np.empty_like(y);folds=[]
  for group in sorted(set(gg)):
   test=gg==group;pp,dd=fit(x[~test],y[~test],spec,starts=4,seed=41+int(test.sum()));cv[test]=evaluate(x[test],pp,spec);folds.append({'held_group':int(group),'n':int(test.sum()),'metrics':metrics(y[test],cv[test]),'parameters':dict(zip(dd['parameter_names'],map(float,pp))),'diagnostics':dd})
  report['cv'][split]={'metrics':metrics(y,cv),'folds':folds}
  for r,actual,estimated in zip(rows,y,cv):predictions.append(dict(model=name,split=split,C=r['C'],M=r['M'],N=r['N'],k=r['k'],R=r['R'],B=r['C']//r['M'],actual=float(actual),predicted=float(estimated)))
  print('CV',name,split,json.dumps(report['cv'][split]['metrics']),flush=True)
 report['seconds']=time.monotonic()-start;write_csv(OUT/f'cv_{name}.csv',predictions);(OUT/f'fit_{name}.json').write_text(json.dumps(report,indent=2));print('MODEL_COMPLETE',name,json.dumps({'parameters':report['parameters'],'train':report['train'],'seconds':report['seconds']}),flush=True)
if __name__=='__main__':main()
