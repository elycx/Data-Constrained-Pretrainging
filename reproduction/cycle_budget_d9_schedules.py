"""Screen five within-cycle schedules from the same d9 prefix checkpoint."""
import argparse
import math
from pathlib import Path
from statistics import mean

from cim_common import E, ROOT, atomic_json, digest
from cycle_budget_d9_lr_floor import PLAN as FLOOR_PLAN, REFERENCE, SOURCE, run_cycles
from cycle_budget_d9_peak_wd import cycle_factors
from cycle_budget_followup import batches_for
from cycle_start_transfer import read_json, write_csv

OUT = SOURCE.with_name("cycle_schedule_probe")
PLAN = OUT / "plan.json"
ORIGINAL = "original"
LABELS = {
    ORIGINAL: "Original",
    "flat_wd": "Flat WD 0.85×",
    "early_wd": "Front-loaded WD, matched total",
    "cosine_lr": "Cosine LR",
    "lr_plateaus": "High and low LR plateaus",
    "higher_lr_peak": "LR peak 1.05×",
}
TRIALS = tuple(name for name in LABELS if name != ORIGINAL)
COLORS = ("#25354b", "#169284", "#9162ad", "#df7736", "#367cb4", "#ad4659")


def original(f):
    return cycle_factors(f, 0)


def factors(name, wd_intercept, f):
    lr, wd = original(f)
    if name == "flat_wd":
        return lr, .85
    if name == "early_wd":
        return lr, wd_intercept - .30 * f
    if name == "cosine_lr":
        return .08 + .46 * (1. + math.cos(math.pi * f)), wd
    if name == "lr_plateaus":
        decay_progress = min(1., max(0., (f - .20) / .60))
        return 1. - .92 * decay_progress, wd
    if name == "higher_lr_peak":
        return 1.05 - .97 * f, wd
    assert name == ORIGINAL
    return lr, wd


def freeze_plan():
    previous = read_json(FLOOR_PLAN)
    control = read_json(REFERENCE)
    assert digest(REFERENCE) == previous["reference_sha256"]
    assert previous["prefix_sha256"] == control["identity"]["prefix_sha256"]
    start, ends = previous["original"]["spec"]["prefix_rows"], previous["cycle_ends"]
    batches = batches_for(start, ends[:1])[previous["prefix_updates"]:]
    fractions = [(b - start) / E for _, b in batches]
    assert len(ends) == 10 and len(fractions) == 41 and fractions[-1] == 1.
    base = [original(f) for f in fractions]
    lr_sum = sum(lr for lr, _ in base)
    decay_sum = sum(lr * wd for lr, wd in base)
    wd_intercept = .70 + .60 * sum(lr * f for (lr, _), f in zip(base, fractions, strict=True)) / lr_sum

    schedules = {}
    for name, label in LABELS.items():
        curve = [factors(name, wd_intercept, f) for f in fractions]
        assert all(0 < lr < 1.1 and 0 < wd <= 1. for lr, wd in curve)
        lr_ratio = sum(lr for lr, _ in curve) / lr_sum
        decay_ratio = sum(lr * wd for lr, wd in curve) / decay_sum
        schedules[name] = dict(label=label, start=list(factors(name, wd_intercept, 0.)), end=list(curve[-1]),
                               lr_sum_ratio=lr_ratio, lr_wd_sum_ratio=decay_ratio)
        print(name, f"sum_lr={lr_ratio:.5f} sum_lr_wd={decay_ratio:.5f}", flush=True)
    assert math.isclose(schedules["early_wd"]["lr_wd_sum_ratio"], 1., abs_tol=1e-12)
    plan = {key: previous[key] for key in ("original", "prefix_path", "prefix_sha256", "prefix_identity",
        "prefix_updates", "total_updates", "cycle_ends", "reference_sha256", "cycle_flops")}
    plan.update(schedules=schedules, early_wd_intercept=wd_intercept, floor_plan_sha256=digest(FLOOR_PLAN))
    if PLAN.exists():
        assert read_json(PLAN) == plan
    else:
        atomic_json(PLAN, plan)


def train(name):
    plan = read_json(PLAN)
    assert digest(REFERENCE) == plan["reference_sha256"]
    complete = OUT / name / "complete.json"
    if complete.exists():
        result = read_json(complete)
        identity = result["identity"]
        hashes = read_json(OUT / "submission.json")["source_sha256"]
        assert identity["plan_sha256"] == digest(PLAN) and identity["schedule"] == name
        assert identity["schedule_sha256"] == hashes["reproduction/cycle_budget_d9_schedules.py"]
        assert identity["source_sha256"] == hashes["reproduction/cycle_budget_d9_lr_floor.py"]
        assert identity["prefix_sha256"] == plan["prefix_sha256"]
        assert [s["row"] for s in result["snapshots"]] == plan["cycle_ends"]
        print("PRESERVE_COMPLETE", name, flush=True)
        return
    wd_intercept = plan["early_wd_intercept"]
    run_cycles(PLAN, OUT / name, lambda fraction: factors(name, wd_intercept, fraction), name,
               schedule_sha256=digest(Path(__file__)))


def report():
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plan = read_json(PLAN)
    assert digest(REFERENCE) == plan["reference_sha256"]
    reference = read_json(REFERENCE)
    baseline = reference["snapshots"]
    rows, summaries, hardware, series = [], [], {}, {}
    hashes = read_json(OUT / "submission.json")["source_sha256"]
    plan_sha256, schedule_sha256 = digest(PLAN), hashes["reproduction/cycle_budget_d9_schedules.py"]
    training_sha256 = hashes["reproduction/cycle_budget_d9_lr_floor.py"]
    for name in LABELS:
        run = reference if name == ORIGINAL else read_json(OUT / name / "complete.json")
        identity = run["identity"]
        assert identity["prefix_sha256"] == plan["prefix_sha256"]
        if name != ORIGINAL:
            assert identity["schedule"] == name and identity["schedule_sha256"] == schedule_sha256
            assert identity["plan_sha256"] == plan_sha256 and identity["source_sha256"] == training_sha256
        snapshots = run["snapshots"]
        assert [s["row"] for s in snapshots] == plan["cycle_ends"]
        hardware[name] = run["hardware"]
        points = []
        for orig, snap in zip(baseline, snapshots, strict=True):
            assert all(orig[key] == snap[key] for key in ("cycle", "epoch", "row", "update"))
            if name != ORIGINAL:
                assert [snap["lr_factor"], snap["wd_factor"]] == plan["schedules"][name]["end"]
            val = snap["val"]
            path = Path(val["path"])
            assert val["tokens"] == orig["val"]["tokens"] and path.stat().st_size == val["tokens"] * 4
            assert digest(path) == val["sha256"]
            assert -np.memmap(path, dtype=np.float32, mode="r").mean(dtype=np.float64) == val["nll"]
            points.append(val["nll"])
            rows.append(dict(schedule=name, cycle=snap["cycle"], epoch=snap["epoch"], validation_nll=val["nll"],
                             delta_vs_original=val["nll"]-orig["val"]["nll"]))
        series[name] = points
        best = min(points)
        summaries.append(dict(schedule=name, first_three_mean=mean(points[:3]), mean_nll=mean(points),
            last_five_mean=mean(points[5:]), best_nll=best, best_cycle=points.index(best)+1, worst_nll=max(points),
            final_nll=points[-1], rise_to_cycle_10=points[-1]-best,
            mean_delta=mean(points)-mean(series[ORIGINAL]), late_delta=mean(points[5:])-mean(series[ORIGINAL][5:]),
            cycles_better=sum(a < b for a, b in zip(points, series[ORIGINAL], strict=True))))
    write_csv(OUT / "curve.csv", rows)
    write_csv(OUT / "comparison.csv", summaries)
    atomic_json(OUT / "summary.json", dict(summaries=summaries, schedules=plan["schedules"], hardware=hardware,
                cycle_flops=plan["cycle_flops"], prefix_sha256=plan["prefix_sha256"]))

    fig, (ax, delta_ax) = plt.subplots(2, 1, sharex=True, figsize=(9.2, 6.8),
                                      height_ratios=[1.6, 1], layout="constrained")
    x = list(range(1, len(baseline)+1))
    markers = ("o", "s", "^", "D", "v", "P")
    for (name, label), color, marker in zip(LABELS.items(), COLORS, markers, strict=True):
        ax.plot(x, series[name], marker=marker, color=color, lw=1.7, ms=4.5, label=label)
        if name != ORIGINAL:
            delta_ax.plot(x, np.subtract(series[name], series[ORIGINAL]), marker=marker, color=color, lw=1.5, ms=4)
    delta_ax.axhline(0, color=COLORS[0], lw=1, alpha=.6)
    ax.set(title="d9 seed 0 · Cycle LR and WD schedules", ylabel="Validation NLL")
    delta_ax.set(xlabel="Cycle after prefix (1 epoch each)", xticks=x, ylabel="NLL − original")
    for axis in (ax, delta_ax):
        axis.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="best")
    fig.savefig(OUT / "curves.png", dpi=200)
    plt.close(fig)
    print("COMPLETE_REPORT", len(rows), len(summaries), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="stage", required=True)
    commands.add_parser("plan")
    commands.add_parser("report")
    commands.add_parser("train").add_argument("arm", choices=range(len(TRIALS)), type=int)
    args = parser.parse_args()
    if args.stage == "train":
        train(TRIALS[args.arm])
    else:
        {"plan": freeze_plan, "report": report}[args.stage]()
