"""Resume preempted dense trajectories and finish scoring once all tuples exist."""
import fcntl
import getpass
import json
import math
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

from dense_search import OUT, read, folder
from cim_common import atomic_json


def cmd(*args):
    return subprocess.check_output(args,text=True).strip()


def tick():
    catalog=read(OUT/"plan.json")
    jobrecords=read(OUT/"jobs.json")
    array0,array1=[r["job"] for r in jobrecords[:2]]
    other=[(8,4),(9,4),(10,4),(11,4),(13,4),(12,4),*[(12,j) for j in (0,1,2,3,5,6,7,8)]]
    full=[(d,i) for d in (10,9) for i in (0,1,2,3,5,6,7,8)]
    cells={cell:f"{array}_{pos}" for array,nums in ((array0,full),(array1,other))
           for pos,cell in enumerate(nums)}
    assert set(cells)=={tuple(x) for x in catalog["grid"]}
    retryfile=OUT/"retries.json"
    history=read(retryfile) if retryfile.exists() else []
    for h in history:
        cells[h["depth"],h["group"]]=h["job"]
    allids=[array0,array1]+[h["job"] for h in history]
    sacct=cmd("sacct","-Xnj",",".join(allids),"-P","-o","JobID%48,State%40,ElapsedRaw,AllocTRES%80")
    states={}
    seconds=0
    for line in sacct.splitlines():
        job,state,elapsed,tres=line.split("|")
        states[job]=state.split()[0]
        if "gres/gpu=1" in tres:
            seconds+=int(elapsed)
    queue={r.split("|")[0]:r.split("|")[1] for r in cmd("squeue","-r","-u",getpass.getuser(),"-h","-o","%i|%T").splitlines() if r}
    status=[]
    for (d,i),job in cells.items():
        p=read(folder(d)/"plan.json")
        target=OUT/f"d{d}"/p["groups"][i]["id"]
        stage="queued"
        ck=target/"cycle/work/restart.json"
        ptr=read(ck)["update"] if ck.exists() else -1
        done=(target/"results.json").exists()
        if done: stage="scored"
        elif (target/"cycle/complete.json").exists(): stage="scoring"
        elif ptr>=0: stage="training"
        state=queue.get(job,states.get(job,"unknown"))
        status.append(dict(depth=d,group=i,job=job,stage=stage,checkpoint=ptr,epochs=p["whole"]-1,slurm=state))
        if done or job in queue or state not in ("PREEMPTED","NODE_FAIL","BOOT_FAIL","TIMEOUT"):
            continue
        if sum(h["depth"]==d and h["group"]==i for h in history)>=7:
            print("NEEDS_INSPECTION",d,i,state,flush=True); continue
        left=0 if stage=="scoring" else p["whole"]-1-max(0,ptr)
        speed={8:.75,9:.92,10:1.1,11:1.3,12:1.55,13:1.75}[d]
        minutes=min(360,max(35,math.ceil(left*speed)+45))
        args=["-N1","-n1","-c8","--mem=48G","--gres=gpu:h100:1","--no-requeue","-t",str(minutes),
              "-J",f"u10-d{d}-g{i}","-o","slurm-%j.out","/cfs/software/slurm/session.sbatch",
              "bash","reproduction/u10_trunk/dense_run.sh",str(d),str(i)]
        estimates=[]
        for part,qos in (("gpu","normal"),("dev","dev")):
            ans=subprocess.run(["sbatch","--test-only","-p",part,"--qos="+qos,*args],capture_output=True,text=True)
            start=re.search(r'to start at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)',ans.stderr+ans.stdout)
            estimates.append((start[1] if start else "9999",part,qos))
        _,part,qos=min(estimates)
        command=["sbatch","--parsable","-p",part,"--qos="+qos,*args]
        new=cmd(*command).split(";")[0]
        assert new.isdigit()
        history.append(dict(depth=d,group=i,previous=job,job=new,checkpoint=ptr,command=command))
        atomic_json(retryfile,history)
        print("RESUBMITTED",d,i,ptr,job,new,flush=True)
    state=dict(updated=datetime.now().astimezone().isoformat(),gpu_hours_including_switched_allocations=seconds/3600,
               done=sum(r["stage"]=="scored" for r in status),cells=status)
    atomic_json(OUT/"status.json",state)
    if state["done"]==len(cells):
        from dense_report import main
        main()
        return True
    return False


if __name__=="__main__":
    with (OUT/"watch.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                if tick(): break
            except subprocess.CalledProcessError as e:
                print("SLURM_DELAY",e,flush=True)
            time.sleep(95)
