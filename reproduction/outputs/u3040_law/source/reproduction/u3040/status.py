"""Read-only login-node status and Slurm accounting for this follow-up."""
import json,csv,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'reproduction/outputs/u3040_law';P=ROOT/'reproduction/plans/u3040_law'
runs=json.loads((P/'runs.json').read_text());groups=list(csv.DictReader((P/'groups.csv').open()))
print('Training complete:',sum((OUT/f'U{r["U"]}/runs'/r['run_id']/'complete.json').exists() for r in runs),'/',len(runs))
print('Selection fitted:',sum((OUT/f'U{r["U"]}/selection/C{r["C"]}_M{r["M"]}_d{r["depth"]}/fitted.json').exists() for r in groups),'/',len(groups))
for key in ['audit_summary.json','law_summary.json']:print(key,(OUT/'report'/key).exists())
subprocess.run(['squeue','-j','31760,31766,31767,31769','-o','%.20i %.9T %.10M %.30R'])
p=subprocess.run(['sacct','-X','-j','31756,31758,31759,31760,31766','--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES','-P'],capture_output=True,text=True)
print(p.stdout)
if p.returncode==0:
 total=0
 for line in p.stdout.splitlines()[1:]:
  v=line.split('|')
  if len(v)>=5 and 'gres/gpu=1' in v[4] and v[3].isdigit():total+=int(v[3])
 print('GPU allocation hours so far:',round(total/3600,4));(OUT/'slurm_gpu_accounting.txt').write_text(p.stdout)
