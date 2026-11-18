import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];out=ROOT/'reproduction/outputs/u3040_law';runs=json.loads((ROOT/'reproduction/plans/u3040_law/runs.json').read_text());missing=[]
for r in runs:
 p=out/f'U{r["U"]}/runs'/r['run_id']/'complete.json'
 if not p.exists():missing.append(r['index']);continue
 x=json.loads(p.read_text());assert x['updates']==r['updates'] and len(x['snapshots'])==r['snapshots']
assert not missing,f'Incomplete trajectories: {missing}'
print('ALL_60_TRAINING_ARTIFACTS_VERIFIED')
