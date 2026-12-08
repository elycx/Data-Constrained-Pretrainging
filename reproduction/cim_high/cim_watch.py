"""Once/minute Slurm budget/recovery controller; lightweight head work."""
import json,os,subprocess,time
from cim_common import BASE,ROOT,atomic_json
from cim_status import status

def main():
    atomic_json(BASE/'monitor.json',dict(pid=os.getpid()));attempts={};start=time.time();previous=None
    while True:
        s=status(False);brief={k:v for k,v in s.items() if k!='jobs'}
        if brief!=previous:print(json.dumps(brief),flush=True);previous=brief
        if s['report_complete']:print('ALL_ARTIFACTS_COMPLETE',flush=True);return
        if s['allocated_gpu_hours']>=19.3 or s['allocated_CPU_only_core_hours']>=64 or time.time()-start>8*3600:
            atomic_json(BASE/'budget_stop.json',dict(time=time.time(),state=brief))
            for r in s['jobs']:
                if r['State']=='PENDING':subprocess.run(['scancel',r['JobID']])
                elif r['State']=='RUNNING':
                    subprocess.run(['scancel','--signal=USR2','--batch',r['JobID']])
                    steps=subprocess.check_output(['squeue','--steps','--jobs='+r['JobID'],'-h','-o','%i'],text=True).split()
                    for step in steps:
                        if step.rsplit('.',1)[-1].isdigit():subprocess.run(['scancel','--signal=TERM',step])
            time.sleep(40)
            for r in s['jobs']:
                if r['State']=='RUNNING':subprocess.run(['scancel',r['JobID']])
            print('BUDGET_STOP; committed checkpoints retained',flush=True);return
        for r in s['jobs']:
            if r['State']!='RUNNING':continue
            p=ROOT/f'slurm-{r["JobID"]}.out'
            if not p.exists():continue
            lines=p.read_text().splitlines()
            if lines and 'Waiting up to 600 seconds' in lines[-1] and 'SAFE_STOP' in '\n'.join(lines[-9:]) and attempts.get(r['JobID'],0)<2:
                subprocess.run(['scancel','--signal=USR1','--batch',r['JobID']]);attempts[r['JobID']]=attempts.get(r['JobID'],0)+1
        time.sleep(55)
if __name__=='__main__':main()
