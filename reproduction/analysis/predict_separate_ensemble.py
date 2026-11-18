"""Frozen paper single baseline plus separately fitted ensemble corrections.
U=20M and the existing architecture/selection recipe only; k is total snapshots.
"""
import argparse,json,math
from pathlib import Path
SUMMARY=Path(__file__).resolve().parents[2]/'reproduction/outputs/separate_ensemble_law/summary.json'
def single_loss(N,R,summary=None):
 if N<=0 or R<1:raise ValueError('N>0 and R>=1 required')
 s=summary or json.loads(SUMMARY.read_text());p=s['base_parameters'];n=N/3e7;r=R/16;q=(R-1)/15
 return p['E']+p['A']*n**(-p['alpha'])+p['B']*r**(-p['beta'])+p['P']*q**p['delta']*n**p['kappa']
def predict_loss(N,R,M=1,k=1,return_parts=False,summary=None):
 if M<1 or k<1:raise ValueError('M and k must be at least1')
 s=summary or json.loads(SUMMARY.read_text());p=s['gain_parameters'];n=N/3e7;r=R/16;base=single_loss(N,R,s);selection=s['selection_H']*(1-1/M);gate=r/(r+p['R_gate_shift']);As=p['D']*n**(-p['snapshot_N_exponent'])*r**(-p['snapshot_R_exponent']);Ad=p['F']*n**(-p['deep_N_exponent'])*r**(-p['deep_R_exponent']);snapshot=gate*As*(1-k**(-p['zeta']));deep=gate*Ad*(1-1/M)**p['mu']*(1-1/k);value=base-selection-snapshot-deep
 return {'single_baseline':base,'selection_gain':selection,'snapshot_gain':snapshot,'deep_gain':deep,'loss':value} if return_parts else value
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--N',type=float,required=True);p.add_argument('--R',type=float,required=True);p.add_argument('--M',type=int,default=1);p.add_argument('--k',type=int,default=1);a=p.parse_args();s=json.loads(SUMMARY.read_text());print(json.dumps({'inputs':vars(a),'prediction':predict_loss(a.N,a.R,a.M,a.k,True,s),'approximate_matched_pool_limit':math.ceil(a.M*a.R/2),'within_observed_M_and_k_ranges':a.M in [1,2,4] and 1<=a.k<=50,'scope':'k is total executed snapshots; fixed U20M and same saved-snapshot recipe; untested M/k or infeasible pools are extrapolations'},indent=2))
