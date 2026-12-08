"""Matched-pool greedy fitting on Slurm GPU; held-out mixture audits run on CPU."""
import argparse,importlib.util,json,math,time
from pathlib import Path
import numpy as np
from cim_common import BASE,ROOT,GRID,MODELS,U,atomic_json
spec=importlib.util.spec_from_file_location('frozen_cim_selector',ROOT/'reproduction/cim_high/cim_select.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
BUDGETS=[150000000,300000000,600000000,1200000000,2400000000,4800000000]
def score(index):
 group=GRID[index];folder=BASE/'selection'/f'C{group["C"]}_M{group["M"]}_d{group["depth"]}'
 if (folder/'fitted.json').exists():print('PRESERVE_FITTED',index);return
 model=next(r for r in MODELS if r['N_paper']==group['N']);f=int(model['decode_budget_flops_per_token'])
 native=old.catalog(group);candidates=old.matched(native,group);ids=[r['id'] for r in candidates]
 logp=np.stack([np.memmap(r['calib']['path'],dtype=np.float32,mode='r') for r in candidates]);fits=old.Fits(logp,ids,BASE/'fits');del logp
 caps=[min(len(ids),i//f) for i in BUDGETS];path,trace=old.greedy(fits,max(caps))
 atomic_json(folder/'matched_greedy_path.json',dict(path=path,trace=trace,candidates=candidates))
 results=[]
 for I,cap in zip(BUDGETS,caps):
  if cap==0:
   results.append(dict(I=I,feasible=False,reason='One member exceeds inference budget'));continue
  eligible=path[:cap];low=min(r['loss'] for r in eligible);chosen=next(r for r in eligible if r['loss']<=low+1e-6)
  keep=[(j,w) for j,w in zip(chosen['subset'],chosen['weights']) if w>0]
  results.append(dict(I=I,feasible=True,kmax=cap,k=len(keep),subset=[j for j,w in keep],weights=[w for j,w in keep],calibration_nll=chosen['loss'],actual_inference_flops=len(keep)*f))
 extra=[]
 for k in [1,2,3,4,8,16,32]:
  if k>len(path):continue
  chosen=path[k-1];keep=[(j,w) for j,w in zip(chosen['subset'],chosen['weights']) if w>0]
  extra.append(dict(requested_k=k,k=len(keep),subset=[j for j,w in keep],weights=[w for j,w in keep],calibration_nll=chosen['loss']))
 atomic_json(folder/'fitted.json',dict(U=U,group=group,model=model,candidates=candidates,results=results,extra_k_points=extra,solver=old.SOLVER))
 print('FITTED',U,index,'new_fits',fits.calls,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);a=p.parse_args();score(a.index)
