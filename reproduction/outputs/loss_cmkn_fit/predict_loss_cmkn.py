"""Evaluate saved descriptive fits; fixed U20M/matched/weighted-greedy policy."""
import argparse,json,math
from pathlib import Path
RESULT=Path(__file__).resolve().parents[2]/'reproduction/outputs/loss_cmkn_fit/fit_results.json'
def predict_loss(C,M,k,N,model='log_quadratic',report=None):
 if min(C,M,k,N)<=0:raise ValueError('C,M,k,N must all be positive')
 report=report or json.loads(RESULT.read_text());p=report['models'][model]['coefficients']
 c,m,t,n=map(math.log,[C/1e17,M,k/4,N/3e7])
 if model.startswith('log_'):
  values={'intercept':1,'log_c':c,'log_m':m,'log_k4':t,'log_n30':n}
  return sum(coef*(values[name] if '*' not in name else math.prod(values[v] for v in name.split('*'))) for name,coef in p.items())
 if model=='generalized_power':
  return p['E']+p['A']*math.exp(-p['alpha']*n)+p['B']*math.exp(p['b_N']*n+p['mu_M']*m-p['beta_C']*c)+p['D']*math.exp(-p['delta']*t-p['eta']*m)
 return p['E']+p['A']*math.exp(-p['alpha']*n)+p['B']*math.exp(p['beta']*(n+m-c))+p['D']*math.exp(-p['delta']*t-p.get('eta',0)*m)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--C',type=float,required=True);p.add_argument('--M',type=int,required=True);p.add_argument('--k',type=int,required=True);p.add_argument('--N',type=float,required=True);a=p.parse_args()
 report=json.loads(RESULT.read_text());print(json.dumps({'inputs':vars(a),'predicted_validation_NLL':{model:predict_loss(a.C,a.M,a.k,a.N,model,report) for model in ['log_quadratic','power']},'within_coordinate_ranges':all(report['ranges'][key][0]<=vars(a)[key]<=report['ranges'][key][1] for key in ['C','M','N','k']),'scope':'U20M, matched pool, weighted greedy; coordinate ranges do not guarantee feasible or tested joint configuration'},indent=2))
