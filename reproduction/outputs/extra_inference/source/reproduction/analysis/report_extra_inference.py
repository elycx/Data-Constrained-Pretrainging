"""Aggregate and audit added inference budgets without changing prior reports."""
import csv,json,hashlib,os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reproduction/outputs/extra_inference';OUT.mkdir(exist_ok=True)
rows=[];manifests=[];fit_count=0;max_gap=0.0
from concurrent.futures import ThreadPoolExecutor
cert_paths=[p for exp in ['u20_cim_fine','u20_cim_high'] for p in (ROOT/'reproduction/outputs'/exp/'fits').glob('*.json')]
def check_cert(p):
 cert=json.loads(p.read_text());assert cert['gap']<=1e-7
 assert abs(sum(cert['weights'])-1)<1e-8
 assert min(cert['weights'])>=0
 return cert['gap']
with ThreadPoolExecutor(max_workers=16) as executor:
 for gap in executor.map(check_cert,cert_paths):
  fit_count+=1;max_gap=max(max_gap,gap)
print('CERTIFICATES_CHECKED',fit_count,max_gap,flush=True)
for exp,dirs in [('u20_cim_fine',['selection','selection_i015','selection_i030']),('u20_cim_high',['selection','selection_extra_i'])]:
 base=ROOT/'reproduction/outputs'/exp
 for folder in dirs:
  files=sorted((base/folder).glob('*/complete.json'))
  expected=45 if exp.endswith('fine') else 12
  assert len(files)==expected,(exp,folder,len(files))
  for p in files:
   manifests.append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
   for r in json.loads(p.read_text())['results']:
    assert r['actual_inference_flops']<=r['I']
    assert len(r['members'])==r['k']
    assert abs(sum(m['weight'] for m in r['members'])-1)<1e-8
    audit=json.loads(Path(r['audit_path']).read_text())
    assert abs(audit['calib']['nll']-r['calibration_nll'])<1e-9
    assert abs(audit['val']['nll']-r['validation_nll'])<1e-9
    rows.append(dict(r,experiment=exp,selection_folder=folder))
keys=[(r['C'],r['I'],r['M'],r['N'],r['pool'],r['method']) for r in rows];assert len(keys)==len(set(keys))
new=[r for r in rows if r['selection_folder']!='selection'];assert len(new)==684,len(new)
fields=list(dict.fromkeys(k for r in rows for k in r))
with (OUT/'comparison.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows])
groups={}
for r in rows:groups.setdefault((r['C'],r['I'],r['M'],r['pool'],r['method']),[]).append(r)
optima=[]
for key,rs in sorted(groups.items()):
 chosen=min(rs,key=lambda r:r['calibration_nll']);diagnostic=min(rs,key=lambda r:r['validation_nll'])
 optima.append(dict(C=key[0],I=key[1],M=key[2],pool=key[3],method=key[4],N_selected_calibration=chosen['N'],k=chosen['k'],validation_nll=chosen['validation_nll'],calibration_nll=chosen['calibration_nll'],N_best_validation_grid=diagnostic['N'],grid_boundary=chosen['N'] in [min(r['N'] for r in rs),max(r['N'] for r in rs)]))
with (OUT/'optima.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(optima[0]));w.writeheader();w.writerows(optima)
baseline={(r['C'],r['M'],r['N'],r['pool'],r['method']):r for r in rows if r['I']==600000000}
deltas=[]
for r in new:
 b=baseline[(r['C'],r['M'],r['N'],r['pool'],r['method'])]
 deltas.append(dict(C=r['C'],I=r['I'],M=r['M'],N=r['N'],pool=r['pool'],method=r['method'],k=r['k'],k_I06=b['k'],validation_delta_vs_I06=r['validation_nll']-b['validation_nll'],calibration_delta_vs_I06=r['calibration_nll']-b['calibration_nll']))
with (OUT/'delta_vs_I06.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(deltas[0]));w.writeheader();w.writerows(deltas)
from render_extra_inference import render
render(rows, OUT)
summary={'fit_certificates_checked':fit_count,'maximum_KKT_gap':max_gap,'total_evaluations':len(rows),'new_evaluations':len(new),'new_groups':114,'slurm_job':os.getenv('SLURM_JOB_ID'),'source_manifests':manifests,'caveats':['Same trained seed bundle and cache; no retraining or independent test.','Grid argmin only; boundary and seed uncertainty remain.','I is an upper bound; candidate pools and selection may leave it unused.']}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
print('REPORT_COMPLETE',OUT,'new_evaluations',len(new))
for r in optima:
 if r['pool']=='matched' and r['method']=='weighted_greedy':print(json.dumps(r))
