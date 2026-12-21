"""Resume interrupted follow-up cells from durable trunk state and repair report dependencies."""
import fcntl
import getpass
import json
import math
import subprocess
from pathlib import Path
from size_search import STUDY, folder, get_plan, read
from cim_common import atomic_json


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def main():
    top=read(STUDY/"selected.json")["depths"]
    jobs=read(STUDY/"jobs.json")
    array=next(r["job"] for r in jobs if r["action"]=="refine")
    report=next(r["job"] for r in jobs if r["action"]=="report")
    log=STUDY/"refinement_retries.json"
    history=read(log) if log.exists() else []
    current={i:f"{array}_{i}" for i in range(16)}
    current.update({r["index"]:r["job"] for r in history})
    joblist=",".join([array]+[r["job"] for r in history])
    states={line.split("|")[0]:line.split("|")[1].split()[0] for line in command("sacct","-Xnj",joblist,"-P","-o","JobID%40,State%40").splitlines() if line}
    queued=set(command("squeue","-r","-h","-u",getpass.getuser(),"-o","%i").splitlines())
    pending=[]
    changed=False
    for i,jid in current.items():
        d=top[i//8]
        plan=get_plan(d)
        group=plan["groups"][[j for j in range(9) if j!=4][i%8]]
        target=folder(d)/group["id"]
        if (target/"results.json").exists():
            continue
        if jid in queued or states.get(jid) not in {"PREEMPTED","NODE_FAIL","TIMEOUT","BOOT_FAIL"}:
            pending.append(jid)
            continue
        if sum(r["index"]==i for r in history)>=5:
            raise RuntimeError(f"Repeated interruptions at {target}")
        ck=target/"cycle/work/restart.json"
        stage=read(ck)["update"] if ck.exists() else 0
        remaining=max(a["last"] for a in plan["arms"])-stage
        minutes=max(25,min(300,math.ceil(remaining*1.45)+16))
        options=["-N1","-n1","-c8","--mem=48G","--gres=gpu:h100:1","--no-requeue","-t",str(minutes),
                 "-J",f"u10-resume-{i:02}","-o","slurm-%j.out","/cfs/software/slurm/session.sbatch","bash",
                 "reproduction/u10_trunk/size_run.sh","refine",str(i)]
        # Prefer the partition where Slurm predicts an earlier placement.
        import re
        starts=[]
        for part,qos in (("gpu","normal"),("dev","dev")):
            try:
                res=subprocess.run(["sbatch","--test-only","-p",part,"--qos="+qos,*options],text=True,capture_output=True)
                when=re.search(r'to start at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)',res.stderr+res.stdout)
                starts.append((when[1] if when else "9999",part,qos))
            except OSError:
                pass
        _,part,qos=min(starts)
        cmd=["sbatch","--parsable","-p",part,"--qos="+qos,*options]
        new=command(*cmd).split(";")[0]
        assert new.isdigit()
        history.append(dict(index=i,job=new,previous=jid,completed=stage,cmd=cmd))
        atomic_json(log,history)
        pending.append(new)
        changed=True
        print("RECOVER",i,d,jid,new,stage,minutes)
    if changed and report in queued:
        subprocess.run(["scontrol","update","JobId="+report,"Dependency=afterok:"+":".join(pending)],check=True)


if __name__=="__main__":
    with (STUDY/"retry.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
