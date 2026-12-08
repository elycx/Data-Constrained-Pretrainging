"""Low-CPU head orchestration: once/minute Slurm queries, budget stops, soft-stop recovery."""
import json
import os
import subprocess
import time
from cim_common import BASE,ROOT,atomic_json
from cim_status import status

def command(args):
    r=subprocess.run(args,text=True,capture_output=True)
    print('CONTROL',args,r.returncode,r.stdout.strip(),r.stderr.strip(),flush=True)

def main():
    atomic_json(BASE/'monitor.json',dict(pid=os.getpid(),role='lightweight head-node Slurm accounting and budget controller'))
    previous=None;stopping=False;selection_start=None;attempts={}
    while True:
        state=status(False)
        summary={k:v for k,v in state.items() if k!='jobs'}
        if summary!=previous:print(json.dumps(summary),flush=True);previous=summary
        if state['report_complete']:print('ALL_ARTIFACTS_COMPLETE',flush=True);return
        if selection_start is None:
            marker=BASE/'selection_started.json'
            if marker.exists():selection_start=json.loads(marker.read_text())['wallclock']
            else:
                jobs=json.loads((BASE/'jobs.json').read_text())
                prefix=str(jobs.get('selection_array',{}).get('job','missing'))+'_'
                active=[r for r in state['jobs'] if r['JobID'].startswith(prefix) and r['State']=='RUNNING']
                if active:
                    selection_start=time.time()-max(int(r['ElapsedRaw']) for r in active)
                    atomic_json(marker,dict(wallclock=selection_start,definition='First new CPU selection allocation, inferred from Slurm elapsed seconds'))
        cpu_limit=state['allocated_cpu_only_hours']>=128 or (selection_start is not None and time.time()-selection_start>=8*3600)
        gpu_limit=state['allocated_gpu_hours']>=11.5
        if gpu_limit or cpu_limit:
            stopping=True;atomic_json(BASE/'budget_stop.json',dict(time=time.time(),state=summary,gpu_limit=gpu_limit,cpu_limit=cpu_limit))
            for r in state['jobs']:
                gpu='gres/gpu=1' in r['AllocTRES']
                if r['State']=='PENDING' or (r['State']=='RUNNING' and ((gpu and gpu_limit) or (not gpu and cpu_limit))):
                    # Resume checkpoint already commits every ~2 minutes. Stop with
                    # ample allowance before the hard GPU cap; release all allocations.
                    if r['State']=='RUNNING' and gpu:
                        command(['scancel','--signal=USR2','--batch',r['JobID']])
                        steps=subprocess.check_output(['squeue','--steps','--jobs='+r['JobID'],'-h','-o','%i'],text=True).split()
                        for step in steps:
                            if step.rsplit('.',1)[-1].isdigit():command(['scancel','--signal=TERM',step])
                    elif r['State']=='PENDING':command(['scancel','--state=PENDING',r['JobID'].split('_')[0]])
                    else:command(['scancel',r['JobID']])
            time.sleep(45)
            for r in state['jobs']:
                if r['State']=='RUNNING':command(['scancel',r['JobID']])
            print('BUDGET_STOPPED; committed checkpoints retained',flush=True);return
        for r in state['jobs']:
            if r['State']!='RUNNING':continue
            p=ROOT/f'slurm-{r["JobID"]}.out'
            if not p.exists():continue
            lines=p.read_text().splitlines();tail='\n'.join(lines[-8:])
            if lines and 'Waiting up to 600 seconds' in lines[-1] and 'SAFE_STOP' in tail:
                count=attempts.get(r['JobID'],0)
                if count<2:
                    command(['scancel','--signal=USR1','--batch',r['JobID']]);attempts[r['JobID']]=count+1
        time.sleep(55)

if __name__=='__main__':main()
