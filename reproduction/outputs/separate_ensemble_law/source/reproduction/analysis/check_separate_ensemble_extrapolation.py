"""Test unseen k tail and M=4 with an explicit external prior on mu."""
import json,os
import numpy as np
from fit_strict_single_base import read_data,fit_selection
from fit_separate_ensemble_terms import OUT,inputs,SPECS,fit_gain,gain_value,base_predict,selection_predict
from fit_paper_snapshot_law import metrics,write_csv
NAME='shared_gate'
def main():
 points,bases,cfgs=read_data();x=inputs(points);y=np.array([r['validation_nll'] for r in points]);g=np.array([r['averaging_gain'] for r in points]);cache=json.loads((OUT/'base_fits.json').read_text());full=cache['full'];spec=SPECS[NAME];config=[(r['C'],r['M'],r['N']) for r in points];maxk={c:max(r['k'] for r,cc in zip(points,config) if cc==c) for c in set(config)};tail=np.array([r['k']==maxk[c] for r,c in zip(points,config)]);out={};preds=[]
 for name,test,mu in [('held_largest_k_per_configuration',tail,None),('held_M4_averaging_mu_fixed_paper112',x[:,2]==4,1.12)]:
  train=(~test)&(x[:,3]>1);p,d=fit_gain(x[train],g[train],spec,24,fixed_mu=mu);gp=gain_value(x[test],p,spec);ct=cfgs if mu is None else [r for r in cfgs if r['M']<4];selection=fit_selection(ct,'constant');pred=base_predict(x[test],full['base'])-selection_predict(x[test],selection)-gp
  out[name]={'test_n':int(test.sum()),'gain_metrics':metrics(g[test],gp),'loss_metrics':metrics(y[test],pred),'gain':d,'selection':selection,'baseline':'Full strict single-trajectory observations available for these recipes; tests ensemble labels only, not new N/R recipes.','prior_mu':mu}
  for r,a,b in zip([r for r,t in zip(points,test) if t],y[test],pred):preds.append(dict(test=name,C=r['C'],M=r['M'],N=r['N'],R=r['R'],k=r['k'],actual=float(a),predicted=float(b)))
 write_csv(OUT/'additional_extrapolation_predictions.csv',preds);(OUT/'additional_extrapolation.json').write_text(json.dumps({'slurm_job':os.getenv('SLURM_JOB_ID'),'tests':out,'notes':['Largest-k test sees smaller-k observations at the same recipes.','Only M=1,2,4 observed. Holding M4 leaves just one nonzero training M level, making free F/mu nonidentifiable. Thus mu is fixed to paper1.12 explicitly for this diagnostic.','No claim of accurate extrapolation to M>4.']},indent=2));print(json.dumps({k:{a:b for a,b in v.items() if a.endswith('metrics')} for k,v in out.items()},indent=2),flush=True)
if __name__=='__main__':main()
