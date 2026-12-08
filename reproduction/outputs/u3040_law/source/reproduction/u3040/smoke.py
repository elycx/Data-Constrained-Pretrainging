"""Light CPU consistency checks of frozen evaluator and the new U extension."""
import csv,json,os,sys
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'reproduction/analysis'))
import fit_law as f
from predict_separate_ensemble import predict_loss
s=json.loads((ROOT/'reproduction/outputs/separate_ensemble_law/summary.json').read_text())
rows=[]
for a in csv.DictReader((ROOT/'reproduction/outputs/separate_ensemble_law/validation_points.csv').open()):
 r=dict(U=20000000)
 for k,v in a.items():
  if k in ['C','M','N','B','k','n_pool']:r[k]=int(v)
  elif k in ['audit_path']:r[k]=v
  else:r[k]=float(v)
 rows.append(r)
bp=[s['base_parameters'][k] for k in f.BASE_NAMES[:-1]]+[0]
gp=[s['gain_parameters'].get(k,0) for k in f.GAIN_NAMES]
x=f.inputs(rows);ours=f.base_value(x,bp)-s['selection_H']*(1-1/x[:,2])-f.gain_value(x,gp)
old=np.array([predict_loss(r['N'],r['R'],r['M'],r['k'],summary=s) for r in rows]);assert np.max(abs(ours-old))<1e-12
p,d=f.fit_gain(rows,False,1);assert np.isfinite(f.gain_value(x,p)).all()
json.dumps(d)
print('U20_EQUIVALENCE_PASSED',float(max(abs(ours-old))),'gain fit',d,flush=True)
for U in [30000000,40000000]:
 for r in rows[:5]:
  a=dict(r,U=U);assert np.isfinite(f.predict([a],(bp,gp,s['selection_H']))).all()
print('NEW_U_EVALUATOR_FINITE_PASSED',flush=True)
