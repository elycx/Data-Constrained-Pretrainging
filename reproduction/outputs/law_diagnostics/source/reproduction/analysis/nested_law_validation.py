"""Select a structural model only inside each held-out trajectory-budget fold."""
import json,csv,os,time
import numpy as np
from fit_paper_snapshot_law import load_rows,metrics,write_csv
from fit_law_alternatives import OUT,SPECS,rows_inputs,groups,fit,evaluate
from fit_two_stage_law import fit_part,base_value,gain_value
CANDIDATES=['power_huber','bounded_huber','shifted_nll_wide','two_stage_bounded_gate_basehuber']
BASELINES={(int(r['C']),int(r['M']),int(r['N'])):float(r['baseline_val']) for r in csv.DictReader((OUT/'single_baselines.csv').open())}
def train_candidate(name,x,y,rows,starts=3,seed=519):
 if name!='two_stage_bounded_gate_basehuber':
  p,d=fit(x,y,SPECS[name],starts=starts,seed=seed);return p,dict(zip(d['parameter_names'],map(float,p)))
 cfg=[(r['C'],r['M'],r['N']) for r in rows];counts={c:cfg.count(c) for c in set(cfg)};weights=np.array([1/counts[c] for c in cfg]);weights/=weights.mean();gy=np.array([BASELINES[c] for c in cfg])-y
 pg,dg=fit_part(x,gy,'gain','bounded',True,weights=weights,starts=starts,seed=seed)
 yy=y+gain_value(x,pg,True);w=x[:,4]/x[:,4].mean();pb,db=fit_part(x,yy,'base','bounded',True,weights=w,starts=starts,seed=seed,objective='huber')
 return (pb,pg),{'base':db['parameters'],'gain':dg['parameters']}
def predict_candidate(name,x,p):
 if name=='two_stage_bounded_gate_basehuber':return base_value(x,p[0],'bounded')-gain_value(x,p[1],True)
 return evaluate(x,p,SPECS[name])
def main():
 _,rows=load_rows();x=rows_inputs(rows);y=np.array([r['validation_nll'] for r in rows]);B=groups(rows,'B');pred=np.empty_like(y);folds=[]
 for held in sorted(set(B)):
  outer_test=B==held;inner_scores={}
  for name in CANDIDATES:
   inner_pred=np.empty(int((~outer_test).sum()));inner_x=x[~outer_test];inner_y=y[~outer_test];inner_B=B[~outer_test]
   for sub in sorted(set(inner_B)):
    te=inner_B==sub;inner_rows=[r for r,t in zip(rows,~outer_test) if t];train_rows=[r for r,t in zip(inner_rows,~te) if t];p,_=train_candidate(name,inner_x[~te],inner_y[~te],train_rows,starts=3,seed=519+int(te.sum()));inner_pred[te]=predict_candidate(name,inner_x[te],p)
   inner_scores[name]=metrics(inner_y,inner_pred)['RMSE']
  chosen=min(inner_scores,key=inner_scores.get);p,parameters=train_candidate(chosen,x[~outer_test],y[~outer_test],[r for r,t in zip(rows,~outer_test) if t],starts=12,seed=519);pred[outer_test]=predict_candidate(chosen,x[outer_test],p);folds.append({'held_B':int(held),'chosen_model':chosen,'inner_B_cv_RMSE':inner_scores,'test_metrics':metrics(y[outer_test],pred[outer_test]),'parameters':parameters})
  print('OUTER_FOLD',int(held),chosen,folds[-1]['test_metrics']['RMSE'],flush=True)
 rs=[dict(model='nested_B_selection',split='B',C=r['C'],M=r['M'],N=r['N'],k=r['k'],B=r['C']//r['M'],actual=float(a),predicted=float(b)) for r,a,b in zip(rows,y,pred)];write_csv(OUT/'cv_nested.csv',rs)
 (OUT/'nested_validation.json').write_text(json.dumps({'slurm_job':os.getenv('SLURM_JOB_ID'),'candidate_models':CANDIDATES,'outer_split':'all configurations sharing trajectory budget B=C/M','inner_split':'same B-group leave-one-out, excluding outer group','metrics':metrics(y,pred),'folds':folds,'caveat':'Candidate families were motivated after exploring the same data; this reduces fold-level selection leakage but is not a wholly untouched external test or independent-seed validation.'},indent=2));print('NESTED_COMPLETE',metrics(y,pred),flush=True)
if __name__=='__main__':main()
