"""Lightweight log/status readout; no GPU computation on head."""
import json
from pathlib import Path
from independent_u20 import BASE
for case,job in json.loads((BASE/'jobs.json').read_text()).items():
 path=Path(f'slurm-{job}.out');lines=path.read_text().splitlines() if path.exists() else []
 progress=next((s for s in reversed(lines) if s.startswith('step ')),'starting')
 snapshot=next((s for s in reversed(lines) if s.startswith('snapshot ')),'')
 print(case,progress,snapshot)
 if any('Waiting up to 600 seconds' in s for s in lines):print('ATTENTION: session retry wait appears')
for arm in ['single64_s0','single64_s1','ensemble64_m2','single128_s0']:
 p=BASE/'scores'/arm/'selection.json'
 if p.exists():
  d=json.loads(p.read_text());print(arm,d['validation_nll'],d['strategy'])
