"""Evaluate exploratory diagnostic candidates; neither is an independently verified law."""
import argparse,bisect,json,math
from pathlib import Path
SUMMARY=Path(__file__).resolve().parents[2]/'reproduction/outputs/law_diagnostics/summary.json'
def predict_loss(C,M,k,N,R=None,candidate='two_stage',summary=None):
 if min(C,M,k,N)<=0:raise ValueError('All inputs must be positive')
 s=summary or json.loads(SUMMARY.read_text());cost={int(a):v for a,v in s['architecture_train_flops_per_padded_token'].items()};grid=sorted(cost)
 if not grid[0]<=N<=grid[-1]:raise ValueError('N outside the studied architecture range')
 if R is None:
  if N in cost:f=cost[N]
  else:
   j=bisect.bisect_left(grid,N);a,b=grid[j-1:j+1];t=math.log(N/a)/math.log(b/a);f=math.exp((1-t)*math.log(cost[a])+t*math.log(cost[b]))
  R=C/(M*20e6*f)
 if R<=1:raise ValueError('Current experiments and recipe are restricted to R>1')
 n=N/3e7;r=R/16;L0=math.log(50304)
 if candidate=='two_stage':
  model=s['models'][s['working_structured_model']];p=model['base']['parameters'];q=model['gain']['parameters'];h=p['A']*n**(-p['alpha'])+p['B']*r**(-p['beta']);base=p['E']+(L0-p['E'])*h/(1+h);gate=r/(r+q['gain_R_shift_in_units16']);gain=gate*(q['D']*(1-k**(-q['zeta']))+q['F']*n**(-q['nu'])*r**(-q['rho'])*(1-1/M)**q['mu']*(1-1/k));return base-gain
 if candidate=='joint_bounded':
  p=s['models'][s['working_joint_model']]['parameters'];h=p['A']*n**(-p['alpha'])+p['B']*r**(-p['beta']);base=p['E']+(L0-p['E'])*h/(1+h);return base+p['D']*k**(-p['zeta'])-p['F']*n**(-p['nu'])*r**(-p['rho'])*(1-1/M)**p['mu']*(1-1/k)
 raise ValueError('Unknown candidate')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--C',type=float,required=True);p.add_argument('--M',type=int,required=True);p.add_argument('--k',type=int,required=True);p.add_argument('--N',type=float,required=True);p.add_argument('--R',type=float);a=p.parse_args();s=json.loads(SUMMARY.read_text());print(json.dumps({'inputs':vars(a),'predicted_NLL':{name:predict_loss(a.C,a.M,a.k,a.N,a.R,name,s) for name in ['two_stage','joint_bounded']},'scope':'Exploratory U20M candidates; no independent-seed or external test validation'},indent=2))
