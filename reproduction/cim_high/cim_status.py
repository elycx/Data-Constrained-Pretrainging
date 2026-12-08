"""Lightweight head accounting; no model or array computation."""
import csv,json,re,subprocess
from cim_common import BASE,atomic_json

def status(verbose=True):
    jobs=json.loads((BASE/'jobs.json').read_text());ids=[v['job'] for v in jobs.values() if isinstance(v,dict) and 'job' in v]
    t=subprocess.check_output(['sacct','-X','-j',','.join(map(str,ids)),'--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES','-P'],text=True)
    rows=list(csv.DictReader(t.splitlines(),delimiter='|'));(BASE/'slurm_accounting.txt').write_text(t)
    gpu=sum(int(r['ElapsedRaw']) for r in rows if 'gres/gpu=1' in r['AllocTRES'])/3600
    cpu=sum(int(r['ElapsedRaw'])*int(re.search(r'(?:^|,)cpu=(\d+)',r['AllocTRES'])[1]) for r in rows if r['AllocTRES'] and 'gres/gpu=' not in r['AllocTRES'])/3600
    done=(BASE/'report/summary.json').exists() and any(r['JobID']==str(jobs.get('report',{}).get('job')) and r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in rows)
    s=dict(trained=len(list((BASE/'runs').glob('*/complete.json'))),total_runs=15,reused_runs=2,scored=len(list((BASE/'selection').glob('*/complete.json'))),total_groups=12,allocated_gpu_hours=gpu,allocated_CPU_only_core_hours=cpu,report_complete=done,jobs=rows)
    atomic_json(BASE/'status.json',s)
    if verbose:print(json.dumps({k:v for k,v in s.items() if k!='jobs'}))
    return s
if __name__=='__main__':status()
