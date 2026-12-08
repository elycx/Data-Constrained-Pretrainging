"""Freeze strict paper single baseline, then fit separate selection/snapshot/deep terms."""
import argparse,csv,json,os,time
import numpy as np
from scipy.optimize import least_squares
from fit_paper_snapshot_law import ROOT,metrics,write_csv
from fit_strict_single_base import read_data
from compare_single_baselines import evaluate as base_value
from fit_law_alternatives import groups
OUT=ROOT/'reproduction/outputs/separate_ensemble_law'
SPECS={
 'constant_snapshot':{'mode':'separate','constant_snapshot':True},
 'variable_snapshot':{'mode':'separate'},
 'shared_gate':{'mode':'separate','gate':True},
 'shared_shape':{'mode':'shared'},
 'M_shape':{'mode':'M_shape'},
 'M_shape_gate':{'mode':'M_shape','gate':True},
 'knee':{'mode':'knee'},
 'knee_gate':{'mode':'knee','gate':True},
}
NAMES=['D','snapshot_N_exponent','snapshot_R_exponent','zeta','F','deep_N_exponent','deep_R_exponent','mu','eta_M','R_gate_shift']
LO=np.array([0,-1.5,-1.5,.05,0,-1.5,-1.5,.2,-1,0.])
HI=np.array([1,1.5,1.5,3,1,1.5,1.5,3,1,4.])
def inputs(rows):return np.array([[r['N']/3e7,r['R']/16,r['M'],r['k'],r['C']/1e17] for r in rows],float)
def gain_value(x,p,spec,jac=False,parts=False):
 n,r,M,k,c=x.T;ln=np.log(n);lr=np.log(r);lm=np.log(M);lk=np.log(k);D,ns,rs,z,F,nd,rd,mu,eta,shift=p
 As=D*np.exp(-ns*ln-rs*lr);Ad=F*np.exp(-nd*ln-rd*lr);h=1-1/M;lh=np.log(np.maximum(h,1e-200));hm=np.exp(mu*lh)*(h>0);J=np.zeros((len(x),10))
 if spec['mode']=='M_shape':zz=z*M**eta
 else:zz=np.full(len(x),z)
 if spec['mode']=='knee':
  ratio=np.maximum(k/M,1);lratio=np.log(ratio);kb=np.exp(-z*lratio);fs=1-kb;dfs=kb*lratio;he=1-1/np.minimum(M,k);lhe=np.log(np.maximum(he,1e-200));fd=np.exp(mu*lhe)*(he>0);dfmu=fd*lhe
 else:
  kb=np.exp(-zz*lk);fs=1-kb;dfs=kb*lk
  if spec['mode'] in ['shared','M_shape']:fd=hm*fs;dfmu=fd*lh
  else:fd=hm*(1-1/k);dfmu=fd*lh
 snap=As*fs;deep=Ad*fd;total=snap+deep
 J[:,0]=np.exp(-ns*ln-rs*lr)*fs;J[:,1]=-snap*ln;J[:,2]=-snap*lr;J[:,4]=np.exp(-nd*ln-rd*lr)*fd;J[:,5]=-deep*ln;J[:,6]=-deep*lr;J[:,7]=Ad*dfmu
 if spec['mode']=='M_shape':J[:,3]=(As+Ad*hm)*dfs*M**eta;J[:,8]=(As+Ad*hm)*dfs*zz*lm
 elif spec['mode']=='shared':J[:,3]=(As+Ad*hm)*dfs
 else:J[:,3]=As*dfs
 if spec.get('gate'):
  gate=r/(r+shift);J*=gate[:,None];J[:,9]=-total*r/(r+shift)**2;snap*=gate;deep*=gate;total*=gate
 if parts:return {'snapshot':snap,'deep':deep,'total':total}
 return (total,J) if jac else total
def fit_gain(x,y,spec,starts=16,fixed_mu=None):
 fixed={8:0.,9:0.}
 if fixed_mu is not None:fixed[7]=fixed_mu
 if spec['mode']=='M_shape':fixed.pop(8)
 if spec.get('gate'):fixed.pop(9)
 if spec.get('constant_snapshot'):fixed.update({1:0.,2:0.})
 free=[j for j in range(10) if j not in fixed];base=np.array([.14,0,0,1.1,.18,.1,.1,1.2,.2,.2]);lo=LO.copy();hi=HI.copy()
 if spec.get('gate'):hi[[2,6]]=.99
 for j,v in fixed.items():base[j]=v
 def unpack(v):p=base.copy();p[free]=v;return p
 config=[tuple(v) for v in x[:,[0,1,2]]];counts={c:config.count(c) for c in set(config)};w=np.array([1/counts[c] for c in config]);w/=w.mean();sw=np.sqrt(w)
 rng=np.random.default_rng(743);sols=[]
 for j in range(starts):
  initial=base.copy()
  if j:
   initial[[0,4]]=np.exp(rng.uniform(np.log(.03),np.log(.4),2));initial[[1,2,5,6]]=rng.uniform(-.3,.6,4);initial[3]=rng.uniform(.5,1.8);initial[7]=rng.uniform(.5,1.8);initial[8]=rng.uniform(-.2,.5);initial[9]=rng.uniform(.03,.7)
  p0=np.clip(initial[free],lo[free]+1e-10,hi[free]-1e-10);sol=least_squares(lambda v:(gain_value(x,unpack(v),spec)-y)*sw,p0,jac=lambda v:gain_value(x,unpack(v),spec,True)[1][:,free]*sw[:,None],bounds=(lo[free],hi[free]),max_nfev=2200,x_scale='jac',ftol=1e-10,xtol=1e-10,gtol=1e-9);sols.append(sol)
 best=min(sols,key=lambda v:v.cost);p=unpack(best.x);return p,{'parameters':dict(zip(NAMES,map(float,p))),'free_parameters':[NAMES[j] for j in free],'success':bool(best.success),'condition':float(np.linalg.cond(best.jac)),'active_bounds':{NAMES[j]:int(v) for j,v in zip(free,best.active_mask)},'starts':starts,'near_optimal_starts':int(sum(v.cost<=best.cost*1.001+1e-12 for v in sols))}
def base_predict(x,base):
 p=np.array(list(base['parameters'].values()));return base_value(x,p,'paper')
def selection_predict(x,s):return s['H']*(1-1/x[:,2])
def main():
 a=argparse.ArgumentParser();a.add_argument('--model',choices=list(SPECS),required=True);args=a.parse_args();name=args.model;spec=SPECS[name];start=time.monotonic();points,bases,cfgs=read_data();x=inputs(points);y=np.array([r['validation_nll'] for r in points]);g=np.array([r['averaging_gain'] for r in points]);cache=json.loads((OUT/'base_fits.json').read_text());train=x[:,3]>1
 # Full-data baseline and selection are frozen before any gain fitting.
 p,d=fit_gain(x[train],g[train],spec,20);gpred=gain_value(x,p,spec);full=cache['full'];basepred=base_predict(x,full['base']);selpred=selection_predict(x,full['selection']['constant']);pred=basepred-selpred-gpred
 # Independent derivative check for all profile boundaries, including k<=M.
 check=np.array([.13,.1,.2,1.2,.15,.2,.3,1.3,.2,.3]);vv,J=gain_value(x,check,spec,True);maxerr=0
 for j in range(10):
  aa=check.copy();bb=check.copy();aa[j]+=1e-6;bb[j]-=1e-6;num=(gain_value(x,aa,spec)-gain_value(x,bb,spec))/2e-6;maxerr=max(maxerr,float(np.max(abs(num-J[:,j]))))
 assert maxerr<1e-6,maxerr
 report={'model':name,'specification':spec,'gain':d,'train_loss':metrics(y,pred),'train_gain':metrics(g,gpred),'cv':{},'gradient_check_max_error':maxerr,'n_validation_points':len(points),'slurm_job':os.getenv('SLURM_JOB_ID')};predictions=[]
 for split in ['C','N','B','config5']:
  gg=groups(points,split);cv=np.empty_like(y);cg=np.empty_like(g);bs=np.empty_like(y);ss=np.empty_like(y);folds=[]
  for held in sorted(set(gg)):
   test=gg==held;tr=(~test)&(x[:,3]>1);pp,dd=fit_gain(x[tr],g[tr],spec,5);cg[test]=gain_value(x[test],pp,spec);frozen=cache['folds'][split][str(int(held))];bs[test]=base_predict(x[test],frozen['base']);ss[test]=selection_predict(x[test],frozen['selection']['constant']);cv[test]=bs[test]-ss[test]-cg[test];folds.append({'held_group':int(held),'loss_metrics':metrics(y[test],cv[test]),'gain_metrics':metrics(g[test],cg[test]),'gain':dd})
  report['cv'][split]={'loss':metrics(y,cv),'gain':metrics(g,cg),'folds':folds}
  for r,actual,estimated,bp,sp,gp in zip(points,y,cv,bs,ss,cg):predictions.append(dict(model=name,split=split,C=r['C'],M=r['M'],N=r['N'],R=r['R'],B=r['B'],k=r['k'],actual=float(actual),predicted=float(estimated),predicted_base=float(bp),predicted_selection=float(sp),predicted_averaging=float(gp),actual_averaging=r['averaging_gain']))
  print('CV',name,split,json.dumps({'loss_RMSE':report['cv'][split]['loss']['RMSE'],'gain_RMSE':report['cv'][split]['gain']['RMSE']}),flush=True)
 report['seconds']=time.monotonic()-start;write_csv(OUT/f'predictions_{name}.csv',predictions);(OUT/f'fit_{name}.json').write_text(json.dumps(report,indent=2));print('MODEL_COMPLETE',name,json.dumps(d['parameters']),flush=True)
if __name__=='__main__':main()
