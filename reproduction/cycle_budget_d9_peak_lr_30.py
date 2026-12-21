"""Measure d9 cycle LR peaks from a common prefix for 30 full cycles."""
import argparse
import math
from pathlib import Path
from statistics import mean

from cim_common import E, atomic_json, digest
from cycle_budget_d9_lr_floor import REFERENCE, run_cycles
from cycle_budget_d9_wd_20 import OUT as PREVIOUS, PLAN as PREVIOUS_PLAN, original as original_rates
from cycle_budget_followup import batches_for
from cycle_start_transfer import read_json, write_csv

OUT = PREVIOUS.with_name("peak_lr_30_cycles")
PLAN = OUT / "plan.json"
CONTROL = "original"
CYCLES = 30
PEAKS = {CONTROL: 1., "peak_110": 1.1, "peak_120": 1.2}
ARMS = tuple(PEAKS)


def rates(peak, fraction):
    lr, wd = original_rates(fraction)
    return lr + (peak - 1.) * (1. - fraction), wd


def freeze_plan():
    previous = read_json(PREVIOUS_PLAN)
    assert digest(REFERENCE) == previous["reference_sha256"]
    spec = previous["original"]["spec"]
    assert (spec["depth"], spec["seed"], spec["prefix_epochs"]) == (9, 0, 62.)
    start = spec["prefix_rows"]
    ends = [start + i * E for i in range(1, CYCLES + 1)]
    assert spec["cycle_ends"][:CYCLES] == ends and ends[:20] == previous["cycle_ends"]
    batches = batches_for(start, ends)
    first = previous["prefix_updates"]
    assert len(batches) == first + 41 * CYCLES and batches[first][0] == start
    fractions = [(b - start) / E for _, b in batches[first:first+41]]
    original = [rates(1., f) for f in fractions]
    schedules = {}
    for name, peak in PEAKS.items():
        points = [rates(peak, f) for f in fractions]
        assert all(wd == base[1] for (_, wd), base in zip(points, original, strict=True))
        assert math.isclose(points[-1][0], .08)
        schedules[name] = dict(peak=peak, first_step_lr=points[0][0], final_step_lr=points[-1][0],
            lr_sum_ratio=sum(lr for lr, _ in points)/sum(lr for lr, _ in original),
            nominal_decay_ratio=sum(lr*wd for lr, wd in points)/sum(lr*wd for lr, wd in original))
        print(name, schedules[name], flush=True)
    manifest = PREVIOUS / CONTROL / "complete.json"
    checkpoint = manifest.with_name("resume.pt")
    control = read_json(manifest)
    assert control["identity"]["schedule"] == CONTROL
    assert control["identity"]["prefix_sha256"] == previous["prefix_sha256"]
    assert control["identity"]["plan_sha256"] == digest(PREVIOUS_PLAN)
    assert [s["row"] for s in control["snapshots"]] == ends[:20]
    stat = checkpoint.stat()
    initial = dict(checkpoint=str(checkpoint), bytes=stat.st_size, inode=stat.st_ino,
                   manifest=str(manifest), manifest_sha256=digest(manifest))
    plan = {k: previous[k] for k in ("original", "prefix_path", "prefix_sha256", "prefix_identity",
                                    "prefix_updates", "reference_sha256")}
    plan.update(schedules=schedules, initial_control=initial, cycle_ends=ends, total_updates=len(batches),
                cycle_flops=(ends[-1]-start)*spec["row_flops"], previous_plan_sha256=digest(PREVIOUS_PLAN))
    if PLAN.exists():
        assert read_json(PLAN) == plan
    else:
        atomic_json(PLAN, plan)


def train(name):
    plan = read_json(PLAN)
    assert digest(REFERENCE) == plan["reference_sha256"]
    peak = plan["schedules"][name]["peak"]
    assert peak == PEAKS[name]
    initial = plan["initial_control"] if name == CONTROL else None
    run_cycles(PLAN, OUT / name, lambda f: rates(peak, f), name,
               schedule_sha256=digest(Path(__file__)), initial=initial)


def report():
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plan = read_json(PLAN)
    plan_sha256, script_sha256 = digest(PLAN), digest(Path(__file__))
    results = {name: read_json(OUT / name / "complete.json") for name in ARMS}
    baseline = results[CONTROL]["snapshots"]
    previous = Path(plan["initial_control"]["manifest"])
    assert digest(previous) == plan["initial_control"]["manifest_sha256"]
    assert baseline[:20] == read_json(previous)["snapshots"]
    rows, summaries, curves = [], [], {}
    for name, result in results.items():
        identity = result["identity"]
        assert (identity["plan_sha256"], identity["schedule_sha256"], identity["schedule"]) == (plan_sha256, script_sha256, name)
        assert identity["prefix_sha256"] == plan["prefix_sha256"]
        snapshots = result["snapshots"]
        assert [s["row"] for s in snapshots] == plan["cycle_ends"]
        nlls = []
        for s, b in zip(snapshots, baseline, strict=True):
            assert all(s[k] == b[k] for k in ("cycle", "row", "epoch", "update"))
            if "wd_factor" in s:
                assert math.isclose(s["wd_factor"], 1.) and math.isclose(s["lr_factor"], .08)
            val = s["val"]
            path = Path(val["path"])
            assert val["tokens"] == b["val"]["tokens"] and path.stat().st_size == 4 * val["tokens"]
            assert digest(path) == val["sha256"]
            nll = float(-np.memmap(path, dtype=np.float32, mode="r").mean(dtype=np.float64))
            assert nll == val["nll"]
            nlls.append(nll)
            rows.append(dict(schedule=name, peak_lr=PEAKS[name], cycle=s["cycle"], epoch=s["epoch"],
                validation_nll=nll, delta_nll=nll-b["val"]["nll"]))
        curves[name] = nlls
        ref = curves[CONTROL]
        best = min(nlls)
        summaries.append(dict(schedule=name, peak_lr=PEAKS[name], cycle_10=nlls[9], cycle_20=nlls[19],
            cycle_30=nlls[29], mean_1_10=mean(nlls[:10]), mean_11_20=mean(nlls[10:20]), mean_21_30=mean(nlls[20:]),
            late_delta=mean(nlls[20:])-mean(ref[20:]), best_nll=best, best_cycle=nlls.index(best)+1,
            rise_from_best=nlls[29]-best, cycles_better=sum(a<b for a,b in zip(nlls,ref,strict=True))))
    write_csv(OUT / "curve.csv", rows)
    write_csv(OUT / "comparison.csv", summaries)
    atomic_json(OUT / "summary.json", dict(summaries=summaries, prefix_sha256=plan["prefix_sha256"],
                schedules=plan["schedules"], cycle_flops=plan["cycle_flops"],
                hardware={name: results[name]["hardware"] for name in ARMS}))
    fig, (ax, delta) = plt.subplots(2, 1, sharex=True, figsize=(8.9, 6.3), height_ratios=(1.6, 1), layout="constrained")
    x = list(range(1, CYCLES + 1))
    for (name, peak), color, marker in zip(PEAKS.items(), ("#34516c", "#177e76", "#c06b2c"), ("o", "s", "^"), strict=True):
        label = "Original peak LR (1.0×)" if name == CONTROL else f"Peak LR {peak:.1f}×"
        ax.plot(x, curves[name], label=label, color=color, marker=marker, lw=1.65, ms=3.5)
        if name != CONTROL:
            delta.plot(x, np.subtract(curves[name], curves[CONTROL]), color=color, marker=marker, lw=1.5, ms=3)
    ax.set(title="d9 seed 0 · Cycle peak learning rate", ylabel="Validation NLL")
    ax.legend(frameon=False)
    delta.axhline(0, color="#34516c", lw=1, alpha=.65)
    delta.set(xlabel="Cycle after prefix (1 epoch each)", ylabel="NLL − original", xticks=(1, 5, 10, 15, 20, 25, 30))
    for panel in (ax, delta):
        panel.grid(axis="y", alpha=.23)
    fig.savefig(OUT / "curves.png", dpi=200)
    plt.close(fig)
    print("COMPLETE_REPORT", len(rows), len(summaries), flush=True)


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
