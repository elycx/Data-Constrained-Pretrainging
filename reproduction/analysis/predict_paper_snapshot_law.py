"""Evaluate the fixed-U paper-based law using C,M,k,N; standard library only."""
import argparse,bisect,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SUMMARY=ROOT/'reproduction/outputs/paper_snapshot_law/summary.json'
def predict_loss(C,M,k,N,R=None,return_components=False,summary=None):
 if min(C,M,k,N)<=0:raise ValueError('C, M, k, N must be positive')
 summary=summary or json.loads(SUMMARY.read_text());p=summary['selected_parameters'];costs={int(a):v for a,v in summary['architecture_train_flops_per_padded_token'].items()}
 if R is None:
  grid=sorted(costs)
  if not grid[0]<=N<=grid[-1]:raise ValueError('N is outside the fitted architecture range')
  if N in costs:cost=costs[N]
  else:
   j=bisect.bisect_left(grid,N);a,b=grid[j-1:j+1];t=math.log(N/a)/math.log(b/a);cost=math.exp((1-t)*math.log(costs[a])+t*math.log(costs[b]))
  R=C/(M*20e6*cost)
 if R<=1:raise ValueError('The fitted recipe and overfitting skeleton require R>1')
 n=N/3e7;r=R/16;q=(R-1)/15
 mode=summary['models'][summary['selected_model']]['specification']['mode'];meff=min(M,k) if mode=='capped' else M
 h=(1-1/meff)**p['mu'];gate=(1-1/k) if mode=='gated' else 1
 parts={'E':p['E'],'capacity':p['A']*n**(-p['alpha']),'training':p['B']*r**(-p['beta']),'overfit':p['P']*q**p['delta']*n**p['kappa'],'finite_k_penalty':p['D']*k**(-p['zeta']),'deep_gain':p['F']*n**(-p['nu'])*r**(-p['rho'])*h*gate}
 loss=parts['E']+parts['capacity']+parts['training']+parts['overfit']+parts['finite_k_penalty']-parts['deep_gain']
 return dict(parts,loss=loss,R=R) if return_components else loss
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--C',type=float,required=True);a.add_argument('--M',type=int,required=True);a.add_argument('--k',type=int,required=True);a.add_argument('--N',type=float,required=True);a.add_argument('--R',type=float);v=a.parse_args();print(json.dumps(predict_loss(v.C,v.M,v.k,v.N,v.R,True),indent=2))
