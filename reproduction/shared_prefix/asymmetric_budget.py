"""Measure asymmetric two-snapshot ensembles under a common cyclic training recipe."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import signal
import time

import numpy as np

from plan import DEPTH, E, MODEL, OUT, ROOT, U
from cim_common import DATA, atomic_json, digest, targets_at

OUTPUT = OUT.parent / "u20_d9_asymmetric_32"
EARLY = (4, 8, 12, 16)
EPOCHS = sorted(set(EARLY) | {32-r for r in EARLY} | {32})
SEEDS = (0, 1)


def recipe():
    ends = [epoch*E for epoch in range(2,33)]
    batches = [(a,min(a+240,stop)) for start,stop in zip([0,E]+ends[:-1],[E]+ends)
               for a in range(start,stop,240)]
    warmup = sum(b <= E for _,b in batches)
    assert [targets_at(epoch*E) for epoch in EPOCHS] == [epoch*U for epoch in EPOCHS]
    assert all(a == prev for (_,prev),(a,_) in zip(batches,batches[1:]))
    assert all(b//E == a//E or b % E == 0 for a,b in batches)
    return (E,ends,batches), warmup


def train():
    import torch
    import train as trainer

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    schedule, warmup = recipe()
    manifest = json.loads((DATA.parent/"data_manifest.json").read_text())
    for split, meta in manifest.items():
        file = DATA/f"{split}.bin"
        assert file.stat().st_size == meta["tokens"]*2 and digest(file) == meta["sha256"]
    spec = dict(fraction=100, prefix_rows=0, recipe_rows=32*E, recipe_epochs=32,
                N=int(MODEL["N_paper"]))
    identity = dict(U=U, depth=DEPTH, spec=spec, seeds=SEEDS, data=manifest,
                    warmup_updates=warmup, snapshot_epochs=EPOCHS,
                    schedule="one warmup epoch followed by identical one-epoch LR cycles",
                    source={str(p.relative_to(ROOT)):digest(p) for p in (
                        Path(__file__),Path(trainer.__file__),ROOT/"upstream/train.py",
                        ROOT/"reproduction/shared_prefix/plan.py",
                        ROOT/"reproduction/cim_high/cim_train.py",
                        ROOT/"reproduction/cim_high/cim_common.py")})
    identity = json.loads(json.dumps(identity))
    record = OUTPUT/"identity.json"
    if record.exists():
        assert json.loads(record.read_text()) == identity
    else:
        atomic_json(record,identity)
    signal.signal(signal.SIGTERM,trainer.stop)
    deadline = time.monotonic()+8400
    for seed in SEEDS:
        trainer.stage(spec,f"seed{seed}",seed,None,deadline,run_root=OUTPUT,keep_restart=False,
                      training_schedule=schedule,snapshot_rows=[e*E for e in EPOCHS],
                      warmup_updates=warmup)
    atomic_json(OUTPUT/"training_complete.json",dict(seeds=SEEDS,epochs=EPOCHS))


def pair_score(first, second, split, weight):
    files = [s[split] for s in (first,second)]
    assert files[0]["tokens"] == files[1]["tokens"]
    arrays = [np.memmap(f["path"],mode="r",dtype=np.float32) for f in files]
    assert all(a.size == files[0]["tokens"] for a in arrays)
    log_w = [np.log(w) if w else -np.inf for w in (weight,1.-weight)]
    total = 0.
    for start in range(0,arrays[0].size,262144):
        a,b = (arr[start:start+262144].astype(np.float64) for arr in arrays)
        total -= np.logaddexp(a+log_w[0],b+log_w[1]).sum()
    return float(total/arrays[0].size)


def score():
    from scipy.optimize import minimize_scalar
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    snapshots = {}
    for seed in SEEDS:
        record = json.loads((OUTPUT/f"seed{seed}/complete.json").read_text())
        assert record["seed"] == seed and record["rows"] == 32*E
        assert [s["epoch"] for s in record["snapshots"]] == EPOCHS
        snapshots[seed] = {int(s["epoch"]):s for s in record["snapshots"]}
    details = []
    singles = []
    for seed in SEEDS:
        for epoch,snap in snapshots[seed].items():
            singles.append(dict(seed=seed,epoch=epoch,
                                calibration_nll=pair_score(snap,snap,"calib",1.),
                                validation_nll=pair_score(snap,snap,"val",1.)))
    for r in EARLY:
        for arm in ("independent","same_trajectory"):
            for a,b in ((0,1),(1,0)) if arm == "independent" else ((0,0),(1,1)):
                first,second = snapshots[a][r],snapshots[b][32-r]

                def objective(weight):
                    return pair_score(first,second,"calib",weight)

                equal_calib = objective(.5)
                equal_val = pair_score(first,second,"val",.5)
                if a == b and r == 16:
                    weight = .5
                else:
                    opt = minimize_scalar(objective,bounds=(0.,1.),method="bounded",
                                          options=dict(xatol=1e-6))
                    assert opt.success
                    weight = min((0.,.5,1.,float(opt.x)),key=objective)
                details.append(dict(r=r,other=32-r,arm=arm,early_seed=a,late_seed=b,
                                    equal_calibration_nll=equal_calib,equal_validation_nll=equal_val,
                                    fitted_early_weight=weight,fitted_calibration_nll=objective(weight),
                                    fitted_validation_nll=pair_score(first,second,"val",weight)))
    rows = []
    for r in EARLY:
        groups = {arm:[d for d in details if d["r"]==r and d["arm"]==arm]
                  for arm in ("independent","same_trajectory")}
        row = dict(r=r,other=32-r)
        for arm,values in groups.items():
            for key in ("equal_validation_nll","equal_calibration_nll","fitted_validation_nll","fitted_early_weight"):
                row[f"{arm}_{key}"] = float(np.mean([d[key] for d in values]))
        row["independent_minus_same_equal_val"] = (
            row["independent_equal_validation_nll"]-row["same_trajectory_equal_validation_nll"])
        rows.append(row)
    for name,data in (("comparison",rows),("seed_pairs",details),("single_checkpoints",singles)):
        with (OUTPUT/f"{name}.csv").open("w",newline="") as handle:
            writer = csv.DictWriter(handle,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    fig,ax = plt.subplots(figsize=(7.7,4.7),layout="constrained")
    for arm,label,color,marker in (
        ("independent","Independent seeds, roles averaged","#007b72","o"),
        ("same_trajectory","Same trajectory, averaged over seeds","#b2552c","s"),
    ):
        ax.plot(EARLY,[r[f"{arm}_equal_validation_nll"] for r in rows],
                color=color,marker=marker,label=label,linewidth=2)
    ax.set(xlabel="Epochs assigned to first endpoint, r",
           ylabel="Validation NLL (nats)",
           title="32-epoch budget split · U=20M, N=64.8M")
    ax.set_xticks(EARLY,[f"{r} + {32-r}" for r in EARLY])
    ax.grid(axis="y",alpha=.25)
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False)
    for extension in ("png","pdf"):
        fig.savefig(OUTPUT/f"comparison.{extension}",dpi=180)
    plt.close(fig)
    atomic_json(OUTPUT/"comparison.json",dict(
        primary="equal weights on probabilities; mean NLL over two seed assignments",
        same_trajectory="mean within-seed pair NLL over seeds 0 and 1; 16+16 is a single snapshot",
        training="common 32-epoch parent recipe, one identical LR cycle until each recorded endpoint",
        rows=rows,details=details,singles=singles))
    print("COMPARISON_COMPLETE",json.dumps(rows),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=("check","train","score"))
    mode = parser.parse_args().command
    assert (U,DEPTH) == (20_000_000,9)
    if mode == "check":
        (_,ends,batches),warmup = recipe()
        print("Epochs",EPOCHS,"cycle endpoints",len(ends),"updates",len(batches),"warmup",warmup)
        return
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/f"{mode}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        (train if mode=="train" else score)()


if __name__ == "__main__":
    main()
