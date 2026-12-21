"""Schedule the structural comparisons under the original Slurm allocation ledger."""
import csv
import math
from datetime import datetime
import time
import subprocess

from design import BASELINE, OUT
from control import CAP, SRC, TERMINAL, accounts, read, results, sha, submit, summary, write

PLAN=OUT/"macro_plan.json"


def prepare():
    if PLAN.exists():
        return
    best=next(r for r in results() if r["seed"]==0)
    configs=[]
    def add(label,mode,params=BASELINE,pattern=("decay",),stable_lr=1.05):
        configs.append(dict(label=label,mode=mode,params=params,pattern=list(pattern),stable_lr=stable_lr,stable_wd=.85))
    add("stable_trunk_independent_1e_decay","trunk")
    add("two_epoch_linear","two")
    add("four_decays_two_stable","periodic",pattern=("decay",)*4+("stable",)*2)
    add("one_epoch_linear_reference","one")
    add("one_epoch_calibration_leader","one",best["params"])
    add("continuous_stable","flat",pattern=("stable",))
    add("two_epoch_tuned","two",best["params"])
    add("two_decays_two_stable","periodic",pattern=("decay","decay","stable","stable"))
    add("stable_trunk_tuned_decay","trunk",best["params"],stable_lr=.85)
    add("six_decays_one_stable_tuned","periodic",best["params"],pattern=("decay",)*6+("stable",))
    add("stable_epoch_then_decay_epoch","periodic",pattern=("stable","decay"))
    write(PLAN,dict(base_plan_sha256=sha(OUT/"plan.json"),worker_sha256=sha(SRC/"macro_worker.py"),
                    runner_sha256=sha(SRC/"macro_run.sh"),seed0_calibration_leader=best["id"],
                    frozen=datetime.now().astimezone().isoformat(),variants=configs,
                    primary="first 30 natural endpoints with actual post-prefix training cost",
                    fixed_compute="15 eligible endpoints within 30 epochs, 30 within 60. Deterministic uniform thinning.",
                    trunk="For each stable epoch restore its complete state after a separate next-data-epoch decay. Charge both paths."))


def macro_table(done):
    cols=["id","label","seed","metric","trained_epochs","snapshots","validation_nll","calibration_nll","post_prefix_flops"]
    row_flops=read(OUT/"plan.json")["spec"]["row_flops"]
    epoch_rows=read(OUT/"plan.json")["spec"]["cycle_ends"][0]-read(OUT/"plan.json")["spec"]["prefix_rows"]
    rows=[]
    for trial in done:
        for metric,e in trial["scores"].items():
            rows.append(dict(id=trial["id"],label=trial["label"],seed=trial["seed"],metric=metric,
                             trained_epochs=e["trained_epochs"],snapshots=e["k"],validation_nll=e["validation_nll"],
                             calibration_nll=e["calibration_nll"],post_prefix_flops=e["trained_epochs"]*epoch_rows*row_flops))
    tmp=OUT/"macro_comparison.tmp"
    with tmp.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=cols)
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda r:(r["metric"],r["seed"],r["calibration_nll"])))
    tmp.replace(OUT/"macro_comparison.csv")
    return rows


def choose(ledger,done,available):
    plan=read(PLAN)
    def trial(c,seed,epochs=60):
        return dict(**c,id=f'm{seed}-{plan["variants"].index(c):02d}-e{epochs}',epochs=epochs,seed=seed,
                    macro=True,macro_plan_sha256=sha(PLAN))
    got={r["id"] for r in done}
    live={r["trial"] for r in ledger if r["state"] not in TERMINAL}
    seen=got|live|{r["trial"] for r in ledger}
    for jid in ledger:
        t=jid["trial"]
        if not t.startswith("m") or t in got|live:
            continue
        if jid["state"] in ("PREEMPTED","NODE_FAIL","TIMEOUT","CANCELLED") and sum(r["trial"]==t for r in ledger)<4:
            cfg=read(OUT/"trials"/t/"trial.json")
            return cfg
    for c in plan["variants"]:
        t=trial(c,0)
        if t["id"] not in seen:
            return t
    # Matched-seed checks of the structural comparison, then promising structural schedules.
    best=sorted((r for r in done if r["seed"]==0 and r["epochs"]==60),
                key=lambda r:r["scores"]["equal_cost_60e_30snap"]["calibration_nll"])
    config_by_label={c["label"]:c for c in plan["variants"]}
    at30=[]
    for path in (OUT/"trials").glob("m0-*-e60/scores/equal_cost_30e_15snap/result.json"):
        cfg=read(path.parents[2]/"trial.json")
        if cfg["mode"] not in ("one","flat"):
            at30.append((read(path)["calibration_nll"],cfg["label"]))
    at30.sort()
    chosen=OUT/"macro_confirmation_order.json"
    if not chosen.exists():
        labels=[plan["variants"][4]["label"]]
        if len(best)>=len(plan["variants"])-1:
            labels.extend(r["label"] for r in best if r["mode"] not in ("one","flat"))
        labels.extend(label for _,label in at30)
        labels.extend(c["label"] for c in plan["variants"])
        write(chosen,list(dict.fromkeys(labels)))
    priorities=[config_by_label[label] for label in read(chosen)]
    # Two 30-epoch seed-1 branches can test two periodic schedules in the same
    # compute as a single 60-epoch replica. Pair each with 15 seed-0 snapshots.
    if {"m1-04-e60","m1-06-e60"} <= seen:
        path=OUT/"periodic_pair_plan.json"
        if not path.exists():
            selected=[]
            for tuned in (False,True):
                group=[r for r in best if r["mode"]=="periodic" and (r["params"]!=BASELINE)==tuned]
                if group:
                    selected.append(group[0]["label"])
            if len(selected)==2:
                write(path,selected)
        if path.exists():
            for label in read(path):
                t=trial(config_by_label[label],1,30)
                if t["id"] not in seen:
                    return t
    for seed in (1,2):
        for c in priorities:
            t=trial(c,seed)
            if t["id"] not in seen:
                return t
    raise RuntimeError("Structural candidate list exhausted")


def paired_trial(runs, done, ordinary, tail_minutes=None):
    prior = set()
    for path in (OUT/"trials").glob("p*/trial.json"):
        cfg = read(path)
        active = any(r["trial"] == cfg["id"] and r["state"] not in TERMINAL for r in runs)
        for left, right in cfg["pairs"]:
            if active or (path.parent/"pairs"/(left+"_"+right)/"result.json").exists():
                prior.add((left,right))
    baseline = {r["seed"]:r["id"] for r in ordinary if r["params"] == BASELINE}
    candidates = [(baseline[0], baseline[1])]
    seed0 = {r["label"]:r for r in done if r["seed"] == 0 and r["epochs"] == 60}
    candidates.extend((seed0[r["label"]]["id"], r["id"]) for r in done if r["seed"] == 1 and r["label"] in seed0)
    if tail_minutes:
        # Change seed 0's schedule against a common seed 1, in calibration order.
        key30 = lambda x:x["scores"]["equal_cost_30e_15snap"]["calibration_nll"]
        lefts = sorted(seed0.values(),key=key30)
        rights = sorted((r for r in done if r["seed"]==1),key=key30)
        for left in lefts:
            candidates.extend((left["id"],right["id"]) for right in rights)
            candidates.append((left["id"],baseline[1]))
        for left in (r for r in ordinary if r["seed"]==0):
            candidates.extend((left["id"],right["id"]) for right in rights)
            candidates.append((left["id"],baseline[1]))
    todo = list(dict.fromkeys(pair for pair in candidates if pair not in prior))
    if not todo:
        return None
    size = max(1,(tail_minutes-2)*3) if tail_minutes else 2
    pairs = [list(pair) for pair in todo[:size]]
    index = sum(r["trial"].startswith("p") for r in runs)
    return dict(id=f"p{index:03d}-shared",label="60 post-prefix epochs, 15 snapshots from each seed",
                paired=True,pairs=pairs,source_sha256=sha(SRC/"paired_score.py"))


def tick_macro():
    records={p.stem:read(p) for p in (OUT/"jobs").glob("*.json")}
    ledger=accounts()
    for jid,r in ledger.items():
        if jid not in records:
            write(OUT/"jobs"/f"{jid}.json",r)
    runs=[records.get(jid,{})|r for jid,r in (records|ledger).items()]
    ordinary=results()
    done=[read(p) for p in (OUT/"trials").glob("*/macro_result.json")]
    summary(ordinary)
    table=macro_table(done)
    live=[r for r in runs if r["state"] not in TERMINAL]
    charged=sum(r["elapsed"] for r in runs if r["state"] in TERMINAL and r["tres"])
    used=sum(r["elapsed"] for r in runs if r["tres"])
    reserve=sum(max(r["limit"]+60,r["elapsed"]+60) for r in live)
    # A pending production reservation need not block an available dev slot.
    dev_slots=8-sum(r["partition"]=="dev" for r in live)
    pending=[r for r in live if r["partition"]=="gpu" and r["state"]=="PENDING" and not r["trial"].startswith("p")]
    if dev_slots>0 and CAP-charged-reserve<121*60:
        for row in pending[:dev_slots]:
            marker=OUT/"reroute"/(row["id"]+".json")
            if not marker.exists():
                write(marker,dict(trial=row["trial"],reason="requeue still-pending macro job on free dev GPU"))
                subprocess.run(["scancel","--state=PENDING",row["id"]],check=False)
    state=dict(updated=datetime.now().astimezone().isoformat(),phase="macro",used_seconds=used,used_gpu_hours=used/3600,
               committed_upper_hours=(charged+reserve)/3600,completed_trials=len(ordinary)+len(done),
               completed_macro=len(done),active=[(r["id"],r["trial"],r["state"]) for r in live],
               failures=[r for r in runs if r["state"] in ("FAILED","OUT_OF_MEMORY","NODE_FAIL")],accounting=runs)
    write(OUT/"status.json",state)
    if not live and CAP-charged<125:
        write(OUT/"final.json",dict(completed=len(ordinary)+len(done),macro_completed=len(done),
             gpu_seconds=charged,unspent_seconds=CAP-charged,macro_comparisons=table,
             baseline_leaderboard="leaderboard.csv",structural_table="macro_comparison.csv"))
        return True
    if len([r for r in state["failures"] if r["trial"].startswith("m")])>=3 and not done:
        raise RuntimeError("Investigate repeated macro failures.")
    pools=(("dev",8),("gpu",8 if CAP-charged>8*3600 else 0))
    if CAP-charged < 10*60:
        pools=(("gpu",1),)
    for part,max_parallel in pools:
        for _ in range(max(0,max_parallel-sum(r["partition"]==part for r in live))):
            available=(CAP-charged-reserve-60)//60
            if available<1:
                break
            audit_id="a0-equal15"
            existing={r["trial"] for r in runs}
            if len(ordinary)>=90 and available>=30 and not any(r["trial"].startswith("s") for r in live) and audit_id not in existing:
                cohort=[r["id"] for r in ordinary if r["seed"]==0]
                t=dict(id=audit_id,label="matched 15-snapshot rescore of completed primary arms",
                       audit=True,cohort=cohort,source_sha256=sha(SRC/"equal15_audit.py"))
                r=submit(t,part,30)
                reserve+=r["limit"]+60
                live.append(r)
                runs.append(r)
                continue
            paired = paired_trial(runs,done,ordinary)
            if paired and available>=4:
                r=submit(paired,part,4)
                reserve+=r["limit"]+60
                live.append(r)
                runs.append(r)
                continue
            if not live and available<45:
                extra=paired_trial(runs,done,ordinary,available)
                if extra:
                    r=submit(extra,part,min(available, max(3, 2+math.ceil(len(extra["pairs"])/2))))
                    reserve+=r["limit"]+60
                    live.append(r)
                    runs.append(r)
                    continue
            t=choose(runs,done,available)
            target=120 if t["epochs"]==60 else 54
            for other in done:
                if t["seed"]>0 and t["epochs"]==60 and other["label"]==t["label"] and other["epochs"]==60:
                    matched=[r for r in runs if r["trial"]==other["id"]]
                    if len(matched)==1 and matched[0]["state"]=="COMPLETED":
                        target=min(target,math.ceil(matched[0]["elapsed"]/60)+10)
            if available<target and live:
                break
            if available<target-8 and not live and t["id"] not in {r["trial"] for r in runs}:
                t=dict(t,epochs=30,id=t["id"].replace("-e60","-e30"))
                if t["id"] in {r["trial"] for r in runs}:
                    t=choose(runs,done,available)
                target=65 if t["epochs"]==30 else 120
            r=submit(t,part,min(available,target))
            reserve+=r["limit"]+60
            live.append(r)
            runs.append(r)
    return False


if __name__=="__main__":
    prepare()
