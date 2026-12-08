"""How well leave-C-out loss predictions rank measured N grids."""
import csv,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'reproduction/outputs/loss_cmkn_fit'
raw=[r for r in csv.DictReader((ROOT/'reproduction/outputs/extra_inference/comparison.csv').open()) if r['pool']=='matched' and r['method']=='weighted_greedy'];cv=list(csv.DictReader((BASE/'cv_predictions.csv').open()));report=json.loads((BASE/'fit_results.json').read_text());result={}
for kind in report['models']:
 d={(int(r['C']),int(r['M']),int(r['N']),int(r['k'])):float(r['predicted']) for r in cv if r['model']==kind and r['split']=='C'};groups={}
 for r in raw:groups.setdefault((r['C'],r['M'],r['I']),[]).append(r)
 n=0;regrets=[]
 for rs in groups.values():
  best=min(rs,key=lambda r:float(r['validation_nll']));pred=min(rs,key=lambda r:d[tuple(int(r[k]) for k in ['C','M','N','k'])]);n+=best['N']==pred['N'];regrets.append(float(pred['validation_nll'])-float(best['validation_nll']))
 result[kind]={'leave_C_out_argmin_N_matches':n,'total':len(groups),'mean_validation_regret':sum(regrets)/len(regrets),'max_validation_regret':max(regrets)}
(BASE/'argmin_diagnostic.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
