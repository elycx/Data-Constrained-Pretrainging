"""Lightweight head-side log summary; performs no model computation."""
import json
from pathlib import Path
from u20_n100 import BASE
for case,job in json.loads((BASE/'jobs.json').read_text()).items():
    path=Path(f'slurm-{job}.out')
    lines=path.read_text().splitlines() if path.exists() else []
    phases=sum('Loaded common checkpoint' in line for line in lines)
    phase='single' if case=='k64' else ['prefix','branch0','branch1'][min(phases,2)]
    progress=next((line for line in reversed(lines) if line.startswith('step ')), 'starting')
    snapshot=next((line for line in reversed(lines) if line.startswith('snapshot ')), '')
    done=(BASE/'selection'/case/'results.json').exists()
    print(case,'DONE' if done else phase,progress, snapshot)
    if any('Waiting up to 600 seconds' in line for line in lines): print('ATTENTION: session retry wait appears in log')
