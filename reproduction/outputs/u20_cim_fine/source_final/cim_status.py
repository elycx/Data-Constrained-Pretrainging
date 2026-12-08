"""Fine-grid lightweight Slurm accounting; counts new allocations only."""
import csv
import json
import os
import re
import subprocess
import time
from pathlib import Path
from cim_common import BASE,ROOT

def atomic_json(path,obj):
    path=Path(path);temp=path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.tmp')
    temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)

def status(verbose=True):
    jobs=json.loads((BASE/'jobs.json').read_text())
    ids=[jobs['gate']]+[j['job'] for j in jobs['pilot_jobs'].values()]
    for name in ['full_model_validation','weight_backend_validation','main_array','selection_array','report_job']:
        if name in jobs:ids.append(jobs[name]['job'])
    ids += [j['job'] for j in jobs.get('report_attempts',[])]
    text=subprocess.check_output(['sacct','-X','-j',','.join(map(str,dict.fromkeys(ids))),
            '--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES','-P'],text=True)
    (BASE/'slurm_accounting.txt').write_text(text)
    rows=list(csv.DictReader(text.splitlines(),delimiter='|'))
    gpu=sum(int(r['ElapsedRaw']) for r in rows if 'gres/gpu=1' in r['AllocTRES'])/3600
    cpu=sum(int(r['ElapsedRaw'])*int(re.search(r'(?:^|,)cpu=(\d+)',r['AllocTRES'])[1])
            for r in rows if r['AllocTRES'] and 'gres/gpu=' not in r['AllocTRES'])/3600
    trained=len(list((BASE/'runs').glob('*/complete.json')))
    scored=len(list((BASE/'selection').glob('*/complete.json')))
    report_job=jobs.get('report_job',{}).get('job')
    done=(BASE/'report/summary.json').exists() and any(r['JobID']==str(report_job) and r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in rows)
    result=dict(trained=trained,total_runs=75,new_trained=trained-30,new_total=45,reused_runs=30,
                scored=scored,total_groups=45,new_scored=scored-18,allocated_gpu_hours=gpu,
                allocated_cpu_only_hours=cpu,report_complete=done,jobs=rows)
    atomic_json(BASE/'status.json',result)
    p=BASE/'task_state.json';task=json.loads(p.read_text());task.update({k:v for k,v in result.items() if k!='jobs'})
    task['phase']='COMPLETE' if done else ('SELECTION_AND_REPORT' if trained==75 else 'TRAINING_AND_SELECTION')
    atomic_json(p,task)
    if verbose:
        print(json.dumps({k:v for k,v in result.items() if k!='jobs'}))
        for r in rows:
            if r['State']!='RUNNING':continue
            p=ROOT/f'slurm-{r["JobID"]}.out'
            if p.exists():
                lines=p.read_text().splitlines()
                progress=[s for s in lines if s.startswith(('PROGRESS','SCORED','RESUME','COMPLETE','[session] Waiting','RuntimeError','Traceback'))]
                print(r['JobID'],progress[-1] if progress else 'initializing / fitting')
    return result

if __name__=='__main__':status()
