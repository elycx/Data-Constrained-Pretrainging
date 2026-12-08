"""Compare matched constant and front-loaded WD schedules over 20 one-epoch cycles."""
import argparse
import math
from pathlib import Path
from statistics import mean

from cim_common import E, atomic_json, digest
from cycle_budget_d9_lr_floor import REFERENCE, run_cycles
from cycle_budget_d9_schedules import OUT as PREVIOUS, PLAN as PREVIOUS_PLAN, factors as previous_factors, original
from cycle_budget_followup import batches_for
from cycle_start_transfer import read_json, write_csv

OUT = PREVIOUS.with_name("wd_schedule_20_cycles")
PLAN = OUT / "plan.json"
CONTROL = "original"
CYCLES = 20
ARMS = (CONTROL, "flat_low", "early_low", "flat_match", "early_match", "early_steep", "flat_high", "early_high")
ARCHIVED_CONTROL = Path("/mnt/oss/.trash/2026-12-08-09/6503601-6503621-resume.pt")


def schedule(config, f):
    lr, wd = original(f)
    if config is not None:
        wd = config["wd_start"] - config["wd_drop"] * f
    return lr, wd


def freeze_plan():
    prior = read_json(PREVIOUS_PLAN)
    assert digest(REFERENCE) == prior["reference_sha256"]
    spec = prior["original"]["spec"]
    start = spec["prefix_rows"]
    ends = [start + i * E for i in range(1, CYCLES + 1)]
    assert spec["cycle_ends"][:CYCLES] == ends
    assert ends[:10] == prior["cycle_ends"]
    batches = batches_for(start, ends)
    assert len(batches) == prior["prefix_updates"] + 41 * CYCLES
    x = [(b - start) / E for _, b in batches[prior["prefix_updates"]:prior["prefix_updates"] + 41]]
    assert len(x) == 41 and x[-1] == 1.
    lr_wd = [original(f) for f in x]
    lr_sum = sum(lr for lr, _ in lr_wd)
    lr_mean_f = sum(lr * f for (lr, _), f in zip(lr_wd, x, strict=True)) / lr_sum
    weighted_flat_wd = sum(lr * wd for lr, wd in lr_wd) / lr_sum
    arms = {CONTROL: None}
    for level, flat in (("low", .95 * weighted_flat_wd), ("match", weighted_flat_wd), ("high", .85)):
        arms["flat_" + level] = dict(wd_start=flat, wd_drop=0.)
        arms["early_" + level] = dict(wd_start=flat + .30 * lr_mean_f, wd_drop=.30)
    arms["early_match"]["wd_start"] = prior["early_wd_intercept"]
    arms["early_steep"] = dict(wd_start=weighted_flat_wd + .60 * lr_mean_f, wd_drop=.60)

    reused = {}
    for name, checkpoint, manifest, old_name in (
        (CONTROL, ARCHIVED_CONTROL, REFERENCE, CONTROL),
        ("early_match", PREVIOUS / "early_wd/resume.pt", PREVIOUS / "early_wd/complete.json", "early_wd"),
        ("flat_high", PREVIOUS / "flat_wd/resume.pt", PREVIOUS / "flat_wd/complete.json", "flat_wd"),
    ):
        completed = read_json(manifest)
        assert completed["identity"]["prefix_sha256"] == prior["prefix_sha256"]
        assert [s["row"] for s in completed["snapshots"]] == ends[:10]
        for f in x:
            assert schedule(arms[name], f) == previous_factors(old_name, prior["early_wd_intercept"], f)
        stat = checkpoint.stat()
        reused[name] = dict(checkpoint=str(checkpoint), bytes=stat.st_size, inode=stat.st_ino,
                            manifest=str(manifest), manifest_sha256=digest(manifest))
    settings = {}
    for name in ARMS:
        config = arms[name]
        pairs = [schedule(config, f) for f in x]
        assert all(lr == original(f)[0] and 0 < wd < 1.1 for f, (lr, wd) in zip(x, pairs, strict=True))
        ratio = sum(lr * wd for lr, wd in pairs) / (lr_sum * weighted_flat_wd)
        settings[name] = dict(config=config, wd_start=schedule(config, 0.)[1], wd_end=pairs[-1][1],
                              nominal_decay_ratio=ratio)
        print(name, settings[name], "resume" if name in reused else "fresh", flush=True)
    for level in ("low", "match", "high"):
        assert math.isclose(settings["flat_" + level]["nominal_decay_ratio"],
                            settings["early_" + level]["nominal_decay_ratio"], abs_tol=1e-12)
    assert math.isclose(settings["early_steep"]["nominal_decay_ratio"], 1.)

    plan = {key: prior[key] for key in ("original", "prefix_path", "prefix_sha256", "prefix_identity",
                                      "prefix_updates", "reference_sha256")}
    plan.update(cycle_ends=ends, total_updates=len(batches), cycle_flops=spec["row_flops"] * (ends[-1] - start),
                settings=settings, initial_checkpoints=reused, previous_plan_sha256=digest(PREVIOUS_PLAN))
    if PLAN.exists():
        assert read_json(PLAN) == plan
    else:
        atomic_json(PLAN, plan)


def train(name):
    plan = read_json(PLAN)
    assert digest(REFERENCE) == plan["reference_sha256"]
    config = plan["settings"][name]["config"]
    run_cycles(PLAN, OUT / name, lambda f: schedule(config, f), name,
               schedule_sha256=digest(Path(__file__)), initial=plan["initial_checkpoints"].get(name))


def report():
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plan = read_json(PLAN)
    plan_sha, script_sha = digest(PLAN), digest(Path(__file__))
    results = {name: read_json(OUT / name / "complete.json") for name in ARMS}
    baseline = results[CONTROL]["snapshots"]
    train_signature = {(s["cycle"], s["update"], s["row"], s["epoch"]) for s in baseline}
    assert len(train_signature) == CYCLES
    curves, rows, comparisons = {}, [], []
    for name, result in results.items():
        identity = result["identity"]
        assert (identity["plan_sha256"], identity["schedule_sha256"], identity["schedule"]) == (plan_sha, script_sha, name)
        assert identity["prefix_sha256"] == plan["prefix_sha256"]
        snapshots = result["snapshots"]
        assert [s["row"] for s in snapshots] == plan["cycle_ends"]
        if name in plan["initial_checkpoints"]:
            point = plan["initial_checkpoints"][name]
            assert digest(Path(point["manifest"])) == point["manifest_sha256"]
            assert snapshots[:10] == read_json(Path(point["manifest"]))["snapshots"]
        curve = []
        for snap, base in zip(snapshots, baseline, strict=True):
            assert (snap["cycle"], snap["update"], snap["row"], snap["epoch"]) in train_signature
            val = snap["val"]
            path = Path(val["path"])
            assert val["tokens"] == base["val"]["tokens"]
            assert path.stat().st_size == 4 * val["tokens"] and digest(path) == val["sha256"]
            assert -np.memmap(path, dtype=np.float32, mode="r").mean(dtype=np.float64) == val["nll"]
            if "wd_factor" in snap:
                assert snap["wd_factor"] == plan["settings"][name]["wd_end"]
                assert math.isclose(snap["lr_factor"], .08)
            curve.append(val["nll"])
            rows.append(dict(schedule=name, cycle=snap["cycle"], epoch=snap["epoch"],
                             validation_nll=val["nll"], delta_vs_original=val["nll"]-base["val"]["nll"]))
        curves[name] = curve
        setting = plan["settings"][name]
        best = min(curve)
        comparisons.append(dict(schedule=name, wd_start=setting["wd_start"], wd_end=setting["wd_end"],
             nominal_decay_ratio=setting["nominal_decay_ratio"], best_nll=best, best_cycle=curve.index(best)+1,
             mean_1_10=mean(curve[:10]), mean_11_20=mean(curve[10:]), mean_16_20=mean(curve[15:]),
             mean_1_20=mean(curve), final_nll=curve[-1], rise_from_best=curve[-1]-best,
             late_delta=mean(curve[10:])-mean(curves[CONTROL][10:]),
             cycles_better=sum(a < b for a,b in zip(curve,curves[CONTROL],strict=True))))
    write_csv(OUT / "curve.csv", rows)
    write_csv(OUT / "comparison.csv", comparisons)
    atomic_json(OUT / "summary.json", dict(results=comparisons, settings=plan["settings"],
                initial_checkpoints=plan["initial_checkpoints"],
                hardware={name: results[name]["hardware"] for name in ARMS},
                prefix_sha256=plan["prefix_sha256"], cycle_flops=plan["cycle_flops"]))
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(11, 7.4), layout="constrained")
    x = list(range(1, CYCLES + 1))
    panels = (("95% of original decay", "flat_low", "early_low"),
              ("100% of original decay", "flat_match", "early_match"),
              ("104.9% of original decay", "flat_high", "early_high"),
              ("Front-loading at matched decay", "early_match", "early_steep"))
    for ax, (title, a, b) in zip(axes.flat, panels, strict=True):
        ax.plot(x, curves[CONTROL], color="#435265", marker="o", lw=1.3, ms=3, label="Original")
        for name, color in ((a, "#a35ba1" if a == "early_match" else "#19867e"),
                            (b, "#c46d31" if b == "early_steep" else "#a35ba1")):
            wd0, wd1 = (plan["settings"][name][key] for key in ("wd_start", "wd_end"))
            label = f"WD {wd0:.3f}×" if wd0 == wd1 else f"WD {wd0:.3f}× → {wd1:.3f}×"
            ax.plot(x, curves[name], color=color, marker="s" if name.startswith("flat") else "^", lw=1.7, ms=3.7, label=label)
        ax.set(title=title, xticks=[1, 5, 10, 15, 20])
        ax.grid(axis="y", alpha=.22)
        ax.legend(frameon=False, fontsize=8, ncol=1)
    fig.suptitle("d9 seed 0 · Weight-decay timing and strength")
    fig.supxlabel("Cycle after prefix")
    fig.supylabel("Validation NLL")
    fig.savefig(OUT / "curves.png", dpi=200)
    plt.close(fig)
    print("COMPLETE_REPORT", len(rows), len(comparisons), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("plan")
    stages.add_parser("report")
    stages.add_parser("train").add_argument("arm", choices=range(len(ARMS)), type=int)
    args = parser.parse_args()
    if args.stage == "train":
        train(ARMS[args.arm])
    else:
        {"plan": freeze_plan, "report": report}[args.stage]()
