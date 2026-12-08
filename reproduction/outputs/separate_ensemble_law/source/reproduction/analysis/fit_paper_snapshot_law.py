"""Fixed-U paper skeleton plus finite-snapshot corrections; CPU Slurm only for fitting.

n=N/30M, r=R/16, q=(R-1)/15, U=20M:
L = E + A*n^-alpha + B*r^-beta + P*q^delta*n^kappa
    - F*n^-nu*r^-rho*h(M,k)^mu + D*k^-zeta.

M is trained independent trajectories; k counts selected snapshots, not trajectories.
The capped variant uses min(M,k) as an upper bound on represented trajectories,
not a claim that all those trajectories receive weight. The gated variant uses
(1-1/M)^mu*(1-1/k). No new model training or ensemble fitting.
"""
import argparse,csv,json,hashlib,math,os,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'reproduction/outputs/extra_inference/comparison.csv'
OUT=ROOT/'reproduction/outputs/paper_snapshot_law'
NAMES=['E','A','alpha','B','beta','P','delta','kappa','F','nu','rho','mu','D','zeta']
LOW=np.array([0,0,.01,0,.01,0,0,0,0,-.5,-.5,.2,0,.01])
HIGH=np.array([4.5,5,2,5,2,5,3,3,1,1.5,1.5,3,1,2])
PAPER_EXP={'alpha':.298,'beta':.408,'delta':.0791,'kappa':.162,'nu':.224,'rho':.263,'mu':1.12}
SPECS={
 'paper_no_k':dict(mode='original',objective='nll',fixed={}),
 'paper_k':dict(mode='additive',objective='nll',fixed={}),
 'paper_k_capped':dict(mode='capped',objective='nll',fixed={}),
 'paper_k_gated':dict(mode='gated',objective='nll',fixed={}),
 'paper_k_capped_huber':dict(mode='capped',objective='paper_huber',fixed={}),
 'paper_k_capped_huber_reduced':dict(mode='capped',objective='paper_huber',fixed={'P':0.,'delta':.0791,'kappa':.162}),
 'paper_k_gated_huber_reduced':dict(mode='gated',objective='paper_huber',fixed={'P':0.,'delta':.0791,'kappa':.162}),
 'paper_no_k_huber':dict(mode='original',objective='paper_huber',fixed={}),
 'paper_k_huber':dict(mode='additive',objective='paper_huber',fixed={}),
 'paper_k_capped_huber_wide':dict(mode='capped',objective='paper_huber',fixed={}),
 'paper_k_capped_huber_shape':dict(mode='capped',objective='paper_huber',fixed={'delta':.0791,'kappa':.162}),
 'paper_exponents_k_capped':dict(mode='capped',objective='nll',fixed=PAPER_EXP),
}
def load_rows(pool='matched',method='weighted_greedy'):
 raw=list(csv.DictReader(SRC.open()));selected={}
 for r in raw:
  if r['pool']!=pool or r['method']!=method:continue
  for k in ['C','M','k','N','I','n_pool','actual_training_flops']:r[k]=int(r[k])
  for k in ['R','validation_nll','calibration_nll']:r[k]=float(r[k])
  key=(r['C'],r['M'],r['N'],r['audit_path'])
  if key not in selected:selected[key]=dict(r,Is=[r['I']])
  else:selected[key]['Is'].append(r['I'])
 return raw,list(selected.values())
def inputs(rows):
 # Actual R from frozen schedules, not the approximate 6N-FLOP conversion.
 return np.array([[r['N']/3e7,r['R']/16,r['M'],r['k'],r['C']/1e17,r['n_pool']] for r in rows],float)
def design(x,spec):
 n,r,m,k,c,K=x.T
 assert np.all(r*16>1)
 ln=np.log(n);lr=np.log(r);lq=np.log((r*16-1)/15);lk=np.log(k)
 eff=np.minimum(m,k) if spec['mode']=='capped' else m
 h=1-1/eff;lh=np.log(np.maximum(h,1e-200));gate=(1-1/k) if spec['mode']=='gated' else np.ones(len(x))
 return ln,lr,lq,lk,h,lh,gate
def evaluate(x,p,spec,jac=False,components=False):
 ln,lr,lq,lk,h,lh,gate=design(x,spec)
 E,A,a,B,b,P,d,kap,F,nu,rho,mu,D,z=p
 na=np.exp(-a*ln);rb=np.exp(-b*lr);qp=np.exp(d*lq+kap*ln)
 gb=np.exp(-nu*ln-rho*lr+mu*lh)*gate*(h>0)
 kb=np.exp(-z*lk) if spec['mode']!='original' else np.zeros(len(x))
 cap=A*na;train=B*rb;over=P*qp;gain=F*gb;snap=D*kb
 value=E+cap+train+over-gain+snap
 if components:return {'E':np.full(len(x),E),'capacity':cap,'training':train,'overfit':over,'deep_gain':gain,'finite_k_penalty':snap,'total':value}
 if not jac:return value
 J=np.column_stack([np.ones(len(x)),na,-cap*ln,rb,-train*lr,qp,over*lq,over*ln,-gb,gain*ln,gain*lr,-gain*lh,kb,-snap*lk])
 return value,J

def fit(x,y,spec,starts=12,seed=71,max_nfev=1800,w_override=None):
 fixed=dict(spec['fixed'])
 if spec['mode']=='original':fixed.update(D=0.,zeta=1.)
 free=[j for j,n in enumerate(NAMES) if n not in fixed]
 template=np.array([2.18,165/(3e7**.298),.298,1759/(20e6*16)**.408,.408,117*15**.0791*(3e7/(20e6)**3.04)**.162,.0791,.162,192/((3e7)**.224*(20e6)**.137*16**.263),.224,.263,1.12,.1,.7])
 for n,v in fixed.items():template[NAMES.index(n)]=v
 weight=np.ones(len(y))
 if spec['objective']=='paper_huber':weight=x[:,4]/x[:,4].mean()
 if w_override is not None:weight*=w_override
 sqrtw=np.sqrt(weight);logy=np.log(y);delta=.001
 def unpack(v):
  p=template.copy();p[free]=v;return p
 def fun(v,needjac=False):
  pred,J=evaluate(x,unpack(v),spec,True)
  if spec['objective']=='nll':res=(pred-y)*sqrtw;JJ=J*sqrtw[:,None]
  else:
   safe=np.maximum(pred,1e-8);err=np.log(safe)-logy;ab=np.abs(err);quad=ab<=delta
   H=np.where(quad,.5*err**2,delta*(ab-.5*delta))
   res=np.sign(err)*np.sqrt(np.maximum(2*weight*H,0))
   factor=np.where(quad,sqrtw,weight*delta/np.maximum(np.abs(res),1e-20))
   JJ=J*(factor/safe*(pred>1e-8))[:,None]
  # Zero in the valid region; provides a recovery gradient for invalid log starts.
  penalty=100*np.minimum(pred-.05,0)
  Jpen=100*J*(pred<.05)[:,None]
  return np.vstack([JJ[:,free],Jpen[:,free]]) if needjac else np.concatenate([res,penalty])
 rng=np.random.default_rng(seed);solutions=[]
 for j in range(starts):
  p0=template.copy()
  if j:
   p0[0]=rng.uniform(1.8,3.9)
   p0[[1,3,5,8,12]]=np.exp(rng.uniform(np.log(.01),np.log(.8),5))
   p0[[2,4,6,7,13]]=rng.uniform(.05,1.1,5)
   p0[[9,10]]=rng.uniform(-.2,.7,2);p0[11]=rng.uniform(.4,1.8)
  v0=np.clip(p0[free],LOW[free]+1e-10,HIGH[free]-1e-10)
  sol=least_squares(fun,v0,jac=lambda v:fun(v,True),bounds=(LOW[free],HIGH[free]),max_nfev=max_nfev,ftol=1e-10,xtol=1e-10,gtol=1e-9,x_scale='jac')
  solutions.append(sol)
 best=min(solutions,key=lambda r:np.sum(r.fun**2));p=unpack(best.x)
 return p,{'success':bool(best.success),'nfev':int(best.nfev),'cost':float(best.cost),'free_parameters':[NAMES[j] for j in free],'active_bounds':{NAMES[j]:int(v) for j,v in zip(free,best.active_mask)},'jacobian_condition':float(np.linalg.cond(best.jac)),'near_optimal_starts':int(sum(s.cost<=best.cost*1.001+1e-12 for s in solutions)),'starts':starts,'best_start_loss':float(best.cost),'all_start_costs':sorted(float(s.cost) for s in solutions),'near_optimal_parameter_ranges':{NAMES[j]:[float(min(unpack(s.x)[j] for s in solutions if s.cost<=best.cost*1.001+1e-12)),float(max(unpack(s.x)[j] for s in solutions if s.cost<=best.cost*1.001+1e-12))] for j in free}}
def metrics(y,p):
 return {'RMSE':float(np.sqrt(np.mean((p-y)**2))),'MAE':float(np.mean(np.abs(p-y))),'max_abs_error':float(np.max(np.abs(p-y))),'R2':float(1-np.sum((p-y)**2)/np.sum((y-y.mean())**2)),'min_prediction':float(p.min())}
def split_groups(rows,split):
 if split!='config5':return np.array([r[split] for r in rows])
 cs=sorted(set((r['C'],r['M'],r['N']) for r in rows));perm=np.random.default_rng(73).permutation(len(cs));mapping={cs[v]:j%5 for j,v in enumerate(perm)}
 return np.array([mapping[(r['C'],r['M'],r['N'])] for r in rows])
def write_csv(path,rows):
 temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
 with temp.open('w') as f:
  fields=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 temp.replace(path)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--pilot',action='store_true');parser.add_argument('--models',nargs='+',choices=list(SPECS),default=list(SPECS));args=parser.parse_args()
 OUT.mkdir(exist_ok=True);raw,rows=load_rows();x=inputs(rows);y=np.array([r['validation_nll'] for r in rows]);results={};predictions=[]
 # Verify analytic gradients independently with a central finite difference.
 spec=SPECS['paper_k_gated'];p=np.array([3,.4,.4,.3,.5,.05,.2,.2,.1,.2,.2,1.1,.1,.6]);value,J=evaluate(x,p,spec,True);err=0.
 for j in range(len(p)):
  pa=p.copy();pb=p.copy();pa[j]+=1e-6;pb[j]-=1e-6;numeric=(evaluate(x,pa,spec)-evaluate(x,pb,spec))/2e-6;err=max(err,float(np.max(np.abs(numeric-J[:,j]))))
 assert err<1e-6,err
 write_csv(OUT/'data.csv',[{k:r[k] for k in ['C','M','k','N','R','n_pool','validation_nll','calibration_nll','Is','audit_path']} for r in rows])
 for name in args.models:
  spec=SPECS[name];start=time.monotonic();p,d=fit(x,y,spec,starts=20 if not args.pilot else 8);yp=evaluate(x,p,spec)
  result={'specification':spec,'parameters':dict(zip(NAMES,map(float,p))),'diagnostics':d,'train':metrics(y,yp),'cv':{}}
  if not args.pilot:
   for split in ['C','N','config5']:
    groups=split_groups(rows,split);cv=np.empty_like(y);folds=[]
    for group in sorted(set(groups)):
     te=groups==group;pp,dd=fit(x[~te],y[~te],spec,starts=5,seed=71+int(te.sum()));cv[te]=evaluate(x[te],pp,spec)
     folds.append({'held_group':int(group),'test_n':int(te.sum()),'metrics':metrics(y[te],cv[te]),'parameters':dict(zip(NAMES,map(float,pp))),'diagnostics':dd})
    result['cv'][split]={'metrics':metrics(y,cv),'folds':folds}
    for r,a,b in zip(rows,y,cv):predictions.append(dict(model=name,split=split,C=r['C'],M=r['M'],N=r['N'],k=r['k'],actual=float(a),predicted=float(b)))
    print('CV_DONE',name,split,json.dumps(result['cv'][split]['metrics']),flush=True)
  result['seconds']=time.monotonic()-start;results[name]=result
  (OUT/f'{name}{"_pilot" if args.pilot else ""}.json').write_text(json.dumps(result,indent=2))
  print('MODEL_DONE',name,json.dumps({'train':result['train'],'parameters':result['parameters'],'condition':d['jacobian_condition'],'seconds':result['seconds']}),flush=True)
 if predictions:write_csv(OUT/(f'cv_predictions_{args.models[0]}.csv' if len(args.models)==1 else 'cv_predictions.csv'),predictions)
 report={'source':str(SRC),'source_sha256':hashlib.sha256(SRC.read_bytes()).hexdigest(),'slurm_job':os.getenv('SLURM_JOB_ID'),'parameter_bounds':{n:[float(a),float(b)] for n,a,b in zip(NAMES,LOW,HIGH)},'unique_primary_points':len(rows),'gradient_check_max_abs_error':err,'models':results,'normalization':{'n':'N/30e6','r':'actual R/16','q':'(actual R-1)/15','k':'actual number of positive-weight selected snapshots','U':20000000},'caveats':['Fixed U: its exponents are absorbed into amplitudes, not estimated.','Actual R from frozen schedule used; approximate 6N compute is not substituted for the measured architecture cost.','Capped min(M,k) is an upper bound on represented trajectories; members may concentrate on fewer seeds.','k selected by policy and correlated with C/M/N; no causal interpretation.','Same single trained seed bundle; exploratory validation response, no independent test.','Repeated I/mixtures deduplicated; config folds can share training trajectories.','Model and objective selection using CV is exploratory; no nested-CV performance guarantee.','Bounded positive amplitudes do not alone guarantee valid asymptotic extrapolation.']}
 (OUT/((f'pilot_{args.models[0]}.json' if args.pilot else f'run_{args.models[0]}.json') if len(args.models)==1 else ('pilot.json' if args.pilot else 'fit_results.json'))).write_text(json.dumps(report,indent=2));print('PAPER_SNAPSHOT_FIT_COMPLETE',flush=True)
if __name__=='__main__':main()
