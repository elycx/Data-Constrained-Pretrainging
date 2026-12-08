"""Lightweight head-node accounting/status query; never imports torch/numpy."""
import csv
import json
import subprocess
import os
import time
from pathlib import Path
from cim_common import BASE,ROOT,atomic_json

def atomic_json(path,obj):
    path=Path(path);temp=path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.tmp')
    temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)

def status(verbose=True):
    jobs=json.loads((BASE/'jobs.json').read_text())
    ids=[jobs['gate']]+[r['job'] for r in jobs['pilot_jobs'].values()]+[jobs['solver_benchmark_job'],jobs['main_array']['job'],jobs['integration_selection']['job'],jobs['selection_array']['job'],jobs['report_job']['job']]
    if 'full_model_validation' in jobs:ids.append(jobs['full_model_validation']['job'])
    if 'fp32_model_validation' in jobs:ids.append(jobs['fp32_model_validation']['job'])
    ids.extend(r['job'] for r in jobs.get('report_attempts',[]))
    ids=list(dict.fromkeys(ids))
    cmd=['sacct','-X','-j',','.join(map(str,ids)),'--format=JobID,State,ExitCode,ElapsedRaw,AllocTRES','-P']
    text=subprocess.check_output(cmd,text=True);(BASE/'slurm_accounting.txt').write_text(text)
    rows=list(csv.DictReader(text.splitlines(),delimiter='|'))
    gpu_seconds=sum(int(r['ElapsedRaw']) for r in rows if 'gres/gpu=1' in r['AllocTRES'])
    cpu_seconds=sum(int(r['ElapsedRaw'])*4 for r in rows if r['AllocTRES'] and 'gres/gpu=' not in r['AllocTRES'])
    trained=len(list((BASE/'runs').glob('*/complete.json')));scored=len(list((BASE/'selection').glob('*/complete.json')))
    report_finished=any(r['JobID']==str(jobs['report_job']['job']) and r['State']=='COMPLETED' and r['ExitCode']=='0:0' for r in rows)
    result=dict(trained=trained,total_runs=48,scored=scored,total_groups=32,allocated_gpu_hours=gpu_seconds/3600,
                allocated_cpu_only_hours=cpu_seconds/3600,report_complete=(BASE/'report/summary.json').exists() and report_finished,jobs=rows)
    atomic_json(BASE/'status.json',result)
    p=BASE/'task_state.json'
    if p.exists():
        task=json.loads(p.read_text());task.update({k:v for k,v in result.items() if k!='jobs'})
        task['phase']='COMPLETE' if result['report_complete'] else ('SELECTION_AND_REPORT' if trained==48 else ('TRAINING_AND_SELECTION' if scored>1 else 'MAIN_TRAINING'))
        atomic_json(p,task)
    if verbose:
        print(json.dumps({k:v for k,v in result.items() if k!='jobs'}))
        for row in rows:
            if row['State']=='RUNNING':
                p=ROOT/f'slurm-{row["JobID"]}.out'
                if p.exists():
                    lines=p.read_text().splitlines()
                    candidates=[x for x in lines if x.startswith(('PROGRESS','SCORED','RESUME','COMPLETE','[session] Waiting','RuntimeError','Traceback'))]
                    print(row['JobID'],candidates[-1] if candidates else 'initializing')
    return result

if __name__=='__main__':status()
