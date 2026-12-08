"""Select a structural model only inside each held-out trajectory-budget fold."""
import json,csv,os,time
import numpy as np
from fit_paper_snapshot_law import load_rows,metrics,write_csv
from fit_law_alternatives import OUT,SPECS,rows_inputs,groups,fit,evaluate
CANDIDATES=['power_huber','bounded_huber','shifted_nll_wide']
def main():
 _,rows=load_rows();x=rows_inputs(rows);y=np.array([r['validation_nll'] for r in rows]);B=groups(rows,'B');pred=np.empty_like(y);folds=[]
 for held in sorted(set(B)):
  outer_test=B==held;inner_scores={}
  for name in CANDIDATES:
   inner_pred=np.empty(int((~outer_test).sum()));inner_x=x[~outer_test];inner_y=y[~outer_test];inner_B=B[~outer_test]
   for sub in sorted(set(inner_B)):
    te=inner_B==sub;p,_=fit(inner_x[~te],inner_y[~te],SPECS[name],starts=3,seed=519+int(te.sum()));inner_pred[te]=evaluate(inner_x[te],p,SPECS[name])
   inner_scores[name]=metrics(inner_y,inner_pred)['RMSE']
  chosen=min(inner_scores,key=inner_scores.get);p,d=fit(x[~outer_test],y[~outer_test],SPECS[chosen],starts=12,seed=519);pred[outer_test]=evaluate(x[outer_test],p,SPECS[chosen]);folds.append({'held_B':int(held),'chosen_model':chosen,'inner_B_cv_RMSE':inner_scores,'test_metrics':metrics(y[outer_test],pred[outer_test]),'parameters':dict(zip(d['parameter_names'],map(float,p)))})
  print('OUTER_FOLD',int(held),chosen,folds[-1]['test_metrics']['RMSE'],flush=True)
 rs=[dict(model='nested_B_selection',split='B',C=r['C'],M=r['M'],N=r['N'],k=r['k'],B=r['C']//r['M'],actual=float(a),predicted=float(b)) for r,a,b in zip(rows,y,pred)];write_csv(OUT/'cv_nested.csv',rs)
 (OUT/'nested_validation.json').write_text(json.dumps({'slurm_job':os.getenv('SLURM_JOB_ID'),'candidate_models':CANDIDATES,'outer_split':'all configurations sharing trajectory budget B=C/M','inner_split':'same B-group leave-one-out, excluding outer group','metrics':metrics(y,pred),'folds':folds,'caveat':'Candidate families were motivated after exploring the same data; this reduces fold-level selection leakage but is not a wholly untouched external test or independent-seed validation.'},indent=2));print('NESTED_COMPLETE',metrics(y,pred),flush=True)
if __name__=='__main__':main()
