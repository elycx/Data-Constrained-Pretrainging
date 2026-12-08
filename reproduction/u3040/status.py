"""Read-only login-node status and Slurm accounting for this follow-up."""
import json,csv,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reproduction/outputs/u3040_law';P=ROOT/'reproduction/plans/u3040_law'
runs=json.loads((P/'runs.json').read_text());groups=list(csv.DictReader((P/'groups.csv').open()))
print('Training complete:',sum((OUT/f'U{r["U"]}/runs'/r['run_id']/'complete.json').exists() for r in runs),'/',len(runs))
print('Selection fitted:',sum((OUT/f'U{r["U"]}/selection/C{r["C"]}_M{r["M"]}_d{r["depth"]}/fitted.json').exists() for r in groups),'/',len(groups))
for key in ['audit_summary.json','law_summary.json']:print(key,(OUT/'report'/key).exists())
submission=json.loads((OUT/'submission.json').read_text())
jobs=submission['jobs']
monitored=','.join(str(jobs[key]) for key in (
 'train_array','selection_array','cpu_audit','cpu_fit',
 'selection_retry','cpu_audit_retry','cpu_fit_retry',
) if key in jobs)
subprocess.run(['squeue','-j',monitored,'-o','%.20i %.9T %.10M %.30R'])
gpu_jobs=[submission['earlier_failed_jobs'][key] for key in (
 'gate_import_conflict','gate_stdlib_name_conflict',
)]
gpu_jobs.extend(jobs[key] for key in (
 'gpu_gate','train_array','selection_array','finalize_completed_updates_26','selection_retry',
) if key in jobs)
p=subprocess.run(['sacct','-X','-j',','.join(map(str,gpu_jobs)),'--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES','-P'],capture_output=True,text=True)
print(p.stdout)
if p.returncode==0:
 total=0
 for line in p.stdout.splitlines()[1:]:
  v=line.split('|')
  if len(v)>=5 and 'gres/gpu=1' in v[4] and v[3].isdigit():total+=int(v[3])
 print('GPU allocation hours so far:',round(total/3600,4));(OUT/'slurm_gpu_accounting.txt').write_text(p.stdout)
