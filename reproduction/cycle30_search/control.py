"""Lightweight submission, resource accounting and adaptive selection on the login node."""
import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time

from design import BASE, OUT, ROOT, BASELINE, broad, factors, key, propose

CAP = 100*3600
SRC = Path(__file__).resolve().parent
TERMINAL = {"COMPLETED","TIMEOUT","FAILED","CANCELLED","PREEMPTED","NODE_FAIL","OUT_OF_MEMORY","BOOT_FAIL","DEADLINE"}


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cmd(*args):
    return subprocess.check_output(args,text=True).strip()


def freeze():
    source = read(BASE/"plan.json")
    sources = source["source_sha256"].copy()
    for name in ("design.py","worker.py","run.sh"):
        p = SRC/name
        sources[str(p.relative_to(ROOT))] = sha(p)
    assert all(sha(ROOT/p)==h for p,h in sources.items())
    prefix = read(BASE/"recovered_prefix.json")
    assert Path(prefix["path"]).stat().st_size == prefix["size"]
    plan = dict(U=source["U"],spec=source["runs"]["shared-s0"],torch=source["torch"],data=source["data"],
                source_sha256=sources,prefix=prefix,prefix_complete_sha256=sha(BASE/"shared-prefix/prefix/complete.json"),
                parent_plan_sha256=sha(BASE/"plan.json"), cycles=30, gpu_hours=100,git=cmd("git","rev-parse","HEAD"),
                metric="All 30 snapshot probabilities, simplex weights fitted on calibration; final held-out validation NLL.",
                search="Broad seed 0, then calibration-ranked adaptive trials, matched data-seed replications near budget end.",
                accounting="One requested H100 per job. Charge actual Slurm allocation elapsed seconds, including retries.")
    if (OUT/"plan.json").exists():
        assert read(OUT/"plan.json")==plan
    else:
        write(OUT/"plan.json",plan)
    for _,p in broad():
        for c in (1,15,30):
            for f in (1/41,.5,1.):
                lr,wd=factors(p,c,f)
                assert math.isfinite(lr) and lr>0 and math.isfinite(wd) and wd>=0


def trial_spec(label,params,seed):
    ident=key(params,seed)
    d=dict(id=ident,params=params,seed=seed,label=label,plan_sha256=sha(OUT/"plan.json"))
    if params in (BASELINE, BASELINE | {"peak":1.}) and seed in (0,1):
        folder = BASE if params==BASELINE else BASE.with_name("u20_c3e18_paper_vs_shared_m2m3")
        d["archive"]=str(folder/f"shared-s{seed}/cycle")
    return d


def accounts():
    rows = cmd("sacct","-X","-n","-P","-u",os.environ["USER"],"-S","2026-12-11T20:20",
               "-o","JobIDRaw,JobName%64,State%36,ElapsedRaw,TimelimitRaw,AllocTRES%100,Partition")
    res = {}
    for line in rows.splitlines():
        jid,name,state,elapsed,minutes,tres,part = line.split("|")
        if name.startswith("c30q-"):
            res[jid]=dict(id=jid,name=name,trial=name[5:],state=state.split()[0].rstrip("+"),
                          elapsed=int(elapsed),limit=int(minutes)*60,partition=part,tres=tres)
    return res


def results():
    items=[read(p) for p in (OUT/"trials").glob("*/result.json")]
    return sorted(items,key=lambda r:r["calibration_nll"])



def matched_decay_trials():
    # In this trainer both optimizers scale the decay update by LR * WD.
    # Match the nominal sum at the exact update positions; Muon's sign mask still varies.
    spec = read(OUT/"plan.json")["spec"]
    epoch_rows = spec["cycle_ends"][0] - spec["prefix_rows"]
    fractions = [min(start+240,epoch_rows)/epoch_rows for start in range(0,epoch_rows,240)]
    def exposure(params, cycle):
        return sum(math.prod(factors(params,cycle,f)) for f in fractions)
    target = exposure(BASELINE,1)
    variants = [dict(peak=x) for x in (.85,1.15,1.30,1.50)]
    variants += [dict(power=x) for x in (.45,.65,1.45,2.0)]
    variants += [dict(peak=x,power=y,floor=z) for x,y,z in (
        (1.2,.60,.025),(.95,.65,.035),(1.35,1.5,.025),(1.15,1.4,.12),
        (.95,.75,.14),(1.30,.75,.045),(1.10,.55,.13))]
    variants += [dict(peak_hold=.22, floor=.035),dict(cosine_mix=1.,floor=.035),
                 dict(wd_start=1.5,wd_end=.25),dict(wd_start=.3,wd_end=1.8),
                 dict(peak=1.20,end_peak_ratio=.75),dict(peak=.90,end_peak_ratio=1.40)]
    for i,mods in enumerate(variants):
        params=BASELINE | mods
        early=target/exposure(params,1)
        late=target/exposure(params,30)
        params.update(wd_start=round(params["wd_start"]*early,5),
                      wd_end=round(params["wd_end"]*early,5),wd_late_ratio=round(late/early,5))
        yield f"matched_lr_wd_{i+1:02d}",params


def propose_next(done, runs, used, index):
    # Previously interrupted runs can resume their own optimizer/checkpoint without changing candidates.
    counts={}
    for r in runs:
        counts[r["trial"]]=counts.get(r["trial"],0)+1
    live={r["trial"] for r in runs if r["state"] not in TERMINAL}
    solved={r["id"] for r in done}
    for r in runs:
        moved = (OUT/"reroute"/(r["id"]+".json")).exists()
        if (r["state"] in ("PREEMPTED","TIMEOUT","NODE_FAIL","BOOT_FAIL") or
                (r["state"]=="CANCELLED" and moved)) and counts[r["trial"]]<4:
            if r["trial"] not in live|solved:
                return read(OUT/"trials"/r["trial"]/"trial.json")
    seen=set(counts)|solved
    parents=[r for r in done if r["seed"]==0]
    if used >= 73*3600:
        cmp = [("control105",BASELINE),("control100",BASELINE|{"peak":1.})]
        cmp += [(r["label"],r["params"]) for r in parents[:8]]
        shortlist = OUT/"confirmation_shortlist.json"
        if not shortlist.exists():
            write(shortlist,cmp)
        for seed in (1,2):
            cmp = list(read(shortlist))
            if used>=82*3600:
                # A late-arriving primary trial can become the new leader.
                cmp[2:2]=[(r["label"],r["params"]) for r in parents[:2]]
            for label,p in cmp:
                if key(p,seed) not in seen:
                    return trial_spec(label,p,seed)
    for label,p in broad():
        if key(p,0) not in seen:
            return trial_spec(label,p,0)
    elevated = next((r for r in parents if r["label"]=="high_floor"),None)
    control = next((r for r in parents if r["label"]=="control105"),None)
    if elevated and control and elevated["calibration_nll"]<control["calibration_nll"] and index%3!=1:
        modifications = [dict(floor=f) for f in (.13,.25,.35,.48,.65)]
        modifications += [dict(floor=f,peak=p) for f,p in ((.25,.90),(.35,.90),(.25,1.20),(.48,1.20))]
        modifications += [dict(floor=.25,wd_start=.7*w,wd_end=w) for w in (.8,.9,1.1)]
        for i,mods in enumerate(modifications):
            p=BASELINE | mods
            if key(p,0) not in seen:
                return trial_spec(f"floor_followup_{i+1:02d}",p,0)
    if parents and used>=65*3600:
        file=OUT/"floor_trend_interactions.json"
        if file.exists():
            interactions=read(file)
        else:
            anchor=parents[0]
            combinations=[(.20,1.10),(.20,1.20),(.28,1.0),(.28,1.12),(.38,1.0),(.14,1.18)]
            interactions=[(f"floor_trend_{anchor['id']}_{i:02d}",
                           anchor["params"]|dict(floor=f,end_peak_ratio=t))
                          for i,(f,t) in enumerate(combinations,1)]
            write(file,interactions)
        for label,p in interactions:
            if key(p,0) not in seen:
                return trial_spec(label,p,0)
    if parents and used>=52*3600 and index%4!=0:
        file=OUT/"late_search_schedules.json"
        if file.exists():
            candidates=read(file)
        else:
            lead=parents[0]
            a=lead["params"]
            variants=[dict(wd_late_ratio=v) for v in (.92,1.08,1.18)]
            variants += [dict(floor=v) for v in (.08,.14,.20)]
            variants += [dict(end_peak_ratio=v) for v in (.90,1.10)]
            variants += [dict(peak_alternation=.12),dict(peak_hold=.10),dict(cosine_mix=.35)]
            candidates=[(f"late_refine_{lead['id']}_{i:02d}",a|v) for i,v in enumerate(variants,1)]
            write(file,candidates)
        for label,p in candidates:
            if key(p,0) not in seen:
                return trial_spec(label,p,0)
    if parents and used>=32*3600 and index%3!=0:
        focus_file=OUT/"focused_schedules.json"
        if focus_file.exists():
            focus=read(focus_file)
        else:
            anchor=parents[0]
            a=anchor["params"]
            # Refine the late-cycle trend separately from within-cycle LR/WD.
            variations=[dict(wd_late_ratio=w) for w in (.82,.92,1.07,1.17,1.32)]
            variations += [dict(floor=f) for f in (.035,.14,.20)]
            variations += [dict(end_peak_ratio=x) for x in (.85,.94,1.09,1.19)]
            variations += [dict(peak_alternation=x) for x in (.09,.17)]
            variations += [dict(wd_start=a["wd_start"]*x,wd_end=a["wd_end"]*x) for x in (.88,1.12)]
            focus=[(f"focus_{anchor['id']}_{i+1:02d}",a|v) for i,v in enumerate(variations)]
            write(focus_file,focus)
        for label,p in focus:
            if key(p,0) not in seen:
                return trial_spec(label,p,0)
    if index%3 != 0:
        for label,p in matched_decay_trials():
            if key(p,0) not in seen:
                return trial_spec(label,p,0)
    for n in range(index,index+500):
        label,p=propose(n,parents)
        if key(p,0) not in seen:
            return trial_spec(label,p,0)
    raise RuntimeError("Could not generate a new schedule")


def summary(done):
    columns=["id","seed","label","validation_nll","delta_vs_seed_control105","calibration_nll",
             *BASELINE,"weighted_member_nll","ensemble_gain","late_minus_early_nll"]
    refs={r["seed"]:r["validation_nll"] for r in done if r["params"]==BASELINE}
    tmp=OUT/"leaderboard.tmp"
    with tmp.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        for row in sorted(done,key=lambda r:(r["seed"],r["calibration_nll"])):
            ref=refs.get(row["seed"])
            writer.writerow(row | row["params"] | {"delta_vs_seed_control105":row["validation_nll"]-ref if ref is not None else ""})
    tmp.replace(OUT/"leaderboard.csv")


def submit(trial,part,minutes):
    d=OUT/"trials"/trial["id"]
    if (d/"trial.json").exists():
        assert read(d/"trial.json")==trial
    else:
        write(d/"trial.json",trial)
    command=["sbatch","--parsable","-p",part,"--qos="+("normal" if part=="gpu" else "dev"),
             "-N1","-n1","-c8","--mem=48G","--gres=gpu:h100:1","--no-requeue","-t",str(minutes),
             "--signal=TERM@120","-J","c30q-"+trial["id"],"-o","slurm-%j.out","--chdir",str(ROOT),
             "/cfs/software/slurm/session.sbatch","bash",str(SRC/("paired_run.sh" if trial.get("paired") else "audit_run.sh" if trial.get("audit") else "macro_run.sh" if trial.get("macro") else "run.sh")),trial["id"]]
    if trial.get("paired"):
        # Each score is atomic; short scoring jobs need no training checkpoint signal.
        command.remove("--signal=TERM@120")
    jid=cmd(*command).split(";")[0]
    assert jid.isdigit()
    record=dict(id=jid,name="c30q-"+trial["id"],trial=trial["id"],state="PENDING",elapsed=0,
                limit=minutes*60,partition=part,tres="",command=command,log=str(ROOT/f"slurm-{jid}.out"),
                submitted_at=datetime.now().astimezone().isoformat())
    write(OUT/"jobs"/f"{jid}.json",record)
    print("SUBMITTED",jid,trial["label"],trial["id"],part,minutes,flush=True)
    return record


def tick():
    ledger=accounts()
    # Accounting may lag after sbatch; keep reserving unreported jobs at their full limits.
    records={p.stem:read(p) for p in (OUT/"jobs").glob("*.json")}
    for jid,r in ledger.items():
        if jid not in records:
            write(OUT/"jobs"/f"{jid}.json",r)
    runs=[records.get(jid,{}) | row for jid,row in (records | ledger).items()]
    done=results()
    summary(done)
    live=[r for r in runs if r["state"] not in TERMINAL]
    used=sum(r["elapsed"] for r in runs if r["tres"])
    # Reserve time limit and Slurm termination grace for every outstanding job.
    charged=sum(r["elapsed"] for r in runs if r["state"] in TERMINAL and r["tres"])
    reserve=sum(max(r["limit"]+60,r["elapsed"]+60) for r in live)
    # Release only still-pending production reservations near the cap if they block
    # shorter jobs on an available GPU. Reuse their trial definitions in dev.
    tail = CAP-charged < 16*3600
    if tail and any(r["partition"]=="gpu" and r["state"]=="PENDING" for r in live):
        for r in live:
            if r["partition"]=="gpu" and r["state"]=="PENDING":
                marker=OUT/"reroute"/(r["id"]+".json")
                if not marker.exists():
                    write(marker,dict(trial=r["trial"],reason="move pending reservation to dev"))
                    subprocess.run(["scancel","--state=PENDING",r["id"]],check=False)
    failure=[r for r in runs if r["state"] in ("FAILED","OUT_OF_MEMORY","NODE_FAIL")]
    write(OUT/"status.json",dict(updated=datetime.now().astimezone().isoformat(),used_gpu_hours=used/3600,
         used_seconds=used,committed_upper_hours=(charged+reserve)/3600,completed_trials=len(done),
         active=[(r["id"],r["trial"],r["state"]) for r in live],failures=failure,accounting=runs))
    if not live and CAP-charged < 125:
        by_seed = {}
        for entry in done:
            by_seed.setdefault(entry["seed"],[]).append(entry)
        ref = key(BASELINE,0).split("-",1)[1]
        rows = []
        for entry in by_seed.get(0,[]):
            variant = entry["id"].split("-",1)[1]
            paired = []
            for seed, entries in sorted(by_seed.items()):
                by_id = {r["id"]:r for r in entries}
                a,b = by_id.get(f"s{seed}-{variant}"),by_id.get(f"s{seed}-{ref}")
                if a and b:
                    paired.append(dict(seed=seed,nll=a["validation_nll"],
                                       delta_vs_peak105=a["validation_nll"]-b["validation_nll"]))
            rows.append(dict(label=entry["label"],id=entry["id"],params=entry["params"],paired=paired))
        with (OUT/"confirmed_comparison.csv").open("w",newline="") as stream:
            writer=csv.writer(stream)
            writer.writerow(["seed0_trial_id","label","seed0_nll","seed1_nll","seed2_nll","mean_paired_delta_vs_control105"])
            for r in rows:
                by_seed_result={p["seed"]:p for p in r["paired"]}
                if set(by_seed_result)!={0,1,2}:
                    continue
                writer.writerow([r["id"],r["label"],*[by_seed_result[i]["nll"] for i in range(3)],
                                 statistics.mean(v["delta_vs_peak105"] for v in r["paired"])])
        write(OUT/"final.json",dict(gpu_seconds=charged,completed=len(done),
             unspent_seconds=CAP-charged,primary="validation NLL of 30-snapshot calibration fit",
             results_in_seed0_calibration_order=rows))
        return True
    if len(failure)>=3 and sum(r["state"]=="COMPLETED" for r in runs[-6:])==0:
        raise RuntimeError("Repeated failed jobs: inspect logs before resubmission")
    # Use normal production queue plus short single-GPU dev jobs; fill any unoccupied slots.
    for part,max_parallel in (("dev",8),("gpu",0 if tail else 8)):
        slots=max_parallel-sum(r["partition"]==part for r in live)
        for _ in range(max(0,slots)):
            minutes=min(70,(CAP-charged-reserve-60)//60)
            if minutes < 1 or (minutes<60 and live):
                break
            trial=propose_next(done,runs,used,len(runs))
            if "archive" in trial:
                minutes=min(minutes,10)
            r=submit(trial,part,minutes)
            reserve+=r["limit"]+60
            runs.append(r)
            live.append(r)
    return False


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["prepare","watch"])
    args=parser.parse_args()
    if args.mode=="prepare":
        return freeze()
    with (OUT/"watch.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                if (OUT/"macro_plan.json").exists():
                    from macro_control import tick_macro
                    finished=tick_macro()
                else:
                    finished=tick()
                if finished:
                    print("BUDGET_COMPLETE",flush=True)
                    break
            except subprocess.CalledProcessError as exc:
                print("SLURM_RETRY",exc,flush=True)
            time.sleep(55)


if __name__=="__main__":
    main()
