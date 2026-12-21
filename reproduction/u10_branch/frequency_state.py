"""Lightweight Slurm status snapshot from the submission host."""
import subprocess
from frequency import OUT,read,atomic_json
jobs=read(OUT/'jobs.json')
cmd=['sacct','-X','-nP','-j',','.join(jobs),'--format=JobID,State%30,ElapsedRaw,AllocTRES%120,ExitCode,Start,End,NodeList']
text=subprocess.check_output(cmd,text=True)
states={}
for line in text.splitlines():
    j,state,seconds,res,code,a,b,node=line.split('|')
    if j in jobs:
        states[j]=dict(state=state.split()[0],seconds=int(seconds),resources=res,code=code,start=a,end=b,node=node)
assert states.keys()==jobs.keys()
(OUT/'accounting.txt').write_text('JobID|State|ElapsedRaw|AllocTRES|ExitCode|Start|End|NodeList\n'+text)
atomic_json(OUT/'states.json',states)
print({j:s['state'] for j,s in states.items()})
