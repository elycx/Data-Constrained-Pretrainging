"""Replay the two C=3e18 shared-prefix branches at a 1.05× cycle peak."""

import argparse
import csv
import hashlib
import math
import shutil
import signal
from pathlib import Path

import cycle_compare_c3e18 as comparison
from cim_common import DATA, ROOT, atomic_json, digest


HISTORY = comparison.OUT
SINGLE = comparison.REFERENCE
OUT = HISTORY.with_name("u20_c3e18_shared_m2_peak105")
PLAN = OUT / "plan.json"
CASE = "shared-m2"
PEAK = 105
RUNS = ("shared-prefix", "shared-s0", "shared-s1")
SCRIPT = ROOT / "reproduction/slurm/cycle_shared_peak105.sh"
OLD_PREFIX = HISTORY / RUNS[0] / "prefix"
TRASH_SOURCE = Path("/mnt/oss/.trash/2026-12-10-10/6565744-6565745-restart_0.pt")
CHECKPOINT_BYTES = 3_375_676_543
PREFIX_DIR = OUT / RUNS[0] / "prefix"
RECOVERY = OUT / "recovered_prefix.json"


def freeze():
    historical_path = HISTORY / "plan.json"
    old = comparison.read_json(historical_path)
    runs = {name: old["runs"][name] for name in RUNS}
    case = old["cases"][CASE]
    assert case["runs"] == list(RUNS[1:]) and case["cycles_per_run"] == 56
    assert runs[RUNS[0]]["prefix_epochs"] == 35 and runs[RUNS[0]]["prefix_updates"] == 1425
    assert old["peak_lr_multiplier"] == 1 and old["U"] == 20_000_000 and old["C"] == 3 * 10**18
    assert RECOVERY.exists() or TRASH_SOURCE.stat().st_size == CHECKPOINT_BYTES
    for split, meta in old["data"].items():
        path = DATA / f"{split}.bin"
        assert path.stat().st_size == 2 * meta["tokens"] and digest(path) == meta["sha256"]
    sources = old["source_sha256"].copy()
    for path, expected in sources.items():
        assert digest(ROOT / path) == expected, path
    for path in (SCRIPT, ROOT / "reproduction/cycle_shared_peak105.py"):
        sources[str(path.relative_to(ROOT))] = digest(path)
    plan = dict(U=old["U"], C=old["C"], runs=runs, cases={CASE: case},
                peak_lr_multiplier=PEAK / 100, inference_budgets=old["inference_budgets"],
                torch=old["torch"], data=old["data"], selection=old["selection"],
                source_sha256=sources, historical_plan_sha256=digest(historical_path),
                prefix=dict(source=str(TRASH_SOURCE), bytes=CHECKPOINT_BYTES,
                            original_complete_sha256=digest(OLD_PREFIX / "complete.json")),
                comparison="Both peak settings restore the original shared prefix with the same branch data seeds.")
    if PLAN.exists():
        assert comparison.read_json(PLAN) == plan
    else:
        atomic_json(PLAN, plan)
    print("PLAN", plan["U"], plan["C"], runs[RUNS[0]]["prefix_epochs"], case["cycles_per_run"], PEAK, flush=True)


def recover_prefix(plan):
    import torch

    pointer = comparison.read_json(OLD_PREFIX / "work/restart.json")
    assert pointer == dict(slot=0, update=1425, row=341810, snapshots=0)
    historical = OLD_PREFIX / "complete.json"
    provenance = comparison.read_json(historical)
    assert digest(historical) == plan["prefix"]["original_complete_sha256"]
    assert provenance["updates"] == pointer["update"] and not provenance["snapshots"]
    local = PREFIX_DIR / "work/restart_0.pt"
    local.parent.mkdir(parents=True, exist_ok=True)
    if not local.exists():
        assert TRASH_SOURCE.stat().st_size == plan["prefix"]["bytes"]
        pending = local.with_suffix(".partial")
        shutil.copyfile(TRASH_SOURCE, pending)
        assert pending.stat().st_size == plan["prefix"]["bytes"]
        pending.replace(local)
    assert local.stat().st_size == plan["prefix"]["bytes"]
    state = torch.load(local, mmap=True, map_location="meta", weights_only=False)
    assert state["identity"] == provenance["identity"] and state["completed"] == pointer["update"]
    assert state["snapshots"] == [] and state["model"] and state["optimizer"]["state"]
    assert all(key in state for key in ("torch_rng", "cuda_rng", "np_rng", "python_rng"))
    with local.open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    atomic_json(local.parent / "restart.json", pointer)
    pending_metadata = PREFIX_DIR / "complete.tmp"
    shutil.copyfile(historical, pending_metadata)
    pending_metadata.replace(PREFIX_DIR / "complete.json")
    atomic_json(RECOVERY, dict(path=str(local), size=local.stat().st_size, sha256=checkpoint_hash,
                               identity=state["identity"], source=str(TRASH_SOURCE), updates=pointer["update"]))
    print("RECOVERED_ORIGINAL_PREFIX", pointer["update"], checkpoint_hash, local, flush=True)


def train_branch(name, plan, runtime):
    assert name in RUNS[1:]
    spec = plan["runs"][name]
    batches, first = comparison.schedule(spec)
    prefix = comparison.read_json(RECOVERY)
    prefix_digest = digest(PREFIX_DIR / "complete.json")
    assert first == prefix["updates"] and prefix_digest == plan["prefix"]["original_complete_sha256"]
    folder = comparison.folder_for(name, spec)
    identity = dict(plan_sha256=digest(PLAN), run=name, stage="cycle", torch=plan["torch"], batch=spec["batch"],
                    peak=PEAK, data_seed=spec["seed"], prefix_complete_sha256=prefix_digest,
                    prefix_checkpoint_sha256=prefix["sha256"])
    result = runtime.train_stage(spec, folder, spec["batch"], identity, batches, first, PEAK, prefix)
    assert [s["cycle"] for s in result["snapshots"]] == list(range(1, 57))


def read_scores(folder, case):
    path = folder / "evaluation" / case / "scores.json"
    record = comparison.read_json(path)
    assert record["plan_sha256"] == digest(folder / "plan.json")
    return {row["I"]: row for row in record["scores"]}


def metrics(row):
    members = row["members"]
    assert math.isclose(math.fsum(m["weight"] for m in members), 1.0, abs_tol=1e-10)
    member_nll = math.fsum(m["weight"] * m["single_validation_nll"] for m in members)
    return dict(k=row["k"], validation_nll=row["validation_nll"], weighted_member_nll=member_nll,
                ensemble_gain=member_nll - row["validation_nll"])


def report(plan):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    new = read_scores(OUT, CASE)
    old = read_scores(HISTORY, CASE)
    paper = read_scores(HISTORY, "paper-m2")
    assert comparison.read_json(HISTORY / "plan.json")["data"] == plan["data"]
    budgets = plan["inference_budgets"]
    assert list(new) == list(old) == list(paper) == budgets
    with (SINGLE / "calibration_selected.csv").open(newline="") as handle:
        single = {int(r["I"]): float(r["validation_nll"]) for r in csv.DictReader(handle) if r["scope"] == "all"}
    assert list(single) == budgets
    records = []
    for budget in budgets:
        first = metrics(old[budget])
        second = metrics(new[budget])
        assert old[budget]["actual_train_flops"] == new[budget]["actual_train_flops"]
        records.append(dict(inference_budget=budget,
                            **{f"peak100_{key}": value for key, value in first.items()},
                            **{f"peak105_{key}": value for key, value in second.items()},
                            peak100_actual_inference_flops=old[budget]["actual_inference_flops"],
                            peak105_actual_inference_flops=new[budget]["actual_inference_flops"],
                            peak105_minus_peak100=second["validation_nll"] - first["validation_nll"],
                            m1_validation_nll=single[budget], paper_m2_validation_nll=paper[budget]["validation_nll"]))

    fig, (curve, scores) = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
    curves = []
    for folder, peak, shade in ((HISTORY, 100, "#964d34"), (OUT, PEAK, "#127e6a")):
        for seed, style in enumerate(("-", "--")):
            branch = f"shared-s{seed}"
            result = comparison.read_json(folder / branch / "cycle/complete.json")
            candidates = result["snapshots"]
            assert [row["cycle"] for row in candidates] == list(range(1, 57))
            points = [dict(peak_lr=peak/100, data_seed=seed, cycle=s["cycle"], epoch=s["epoch"],
                           validation_nll=s["val"]["nll"]) for s in candidates]
            curves.extend(points)
            curve.plot([p["epoch"] for p in points], [p["validation_nll"] for p in points], style, color=shade,
                       label=f"{peak/100:.2f}× · seed {seed}")
    for label, key, shade in (
        ("Shared 1.05×", "peak105_validation_nll", "#127e6a"),
        ("Shared 1.00×", "peak100_validation_nll", "#964d34"),
        ("M=1", "m1_validation_nll", "#286892"),
        ("Paper independent M=2", "paper_m2_validation_nll", "#765588"),
    ):
        scores.plot([i / 1e9 for i in budgets], [r[key] for r in records], "o-", label=label, color=shade)
    curve.set(xlabel="Training epoch per branch", ylabel="Snapshot validation NLL (nats)", title="Shared M=2 branches")
    scores.set(xlabel="Inference budget (GFLOPs/token)", ylabel="Ensemble validation NLL (nats)",
               title="Calibration-fitted ensembles", xticks=[i / 1e9 for i in budgets])
    for axis in (curve, scores):
        axis.grid(axis="y", alpha=.25)
        axis.legend(frameon=False)
    fig.suptitle("Shared-prefix M=2 at U=20M, C=3e18 FLOPs")
    fig.savefig(OUT / "validation_comparison.png", dpi=170)
    comparison.write_csv(OUT / "comparison.csv", records)
    comparison.write_csv(OUT / "curves.csv", curves)
    atomic_json(OUT / "results.json", dict(comparison=records, recovered_original_prefix=True, snapshots=112,
                                          plan_sha256=digest(PLAN)))
    print("REPORT_COMPLETE", OUT, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "recover", "train", "score", "report"))
    parser.add_argument("name", nargs="?", choices=RUNS)
    args = parser.parse_args()
    if args.mode == "plan":
        return freeze()
    plan = comparison.read_json(PLAN)
    if args.mode == "recover":
        return recover_prefix(plan)
    if args.mode == "report":
        return report(plan)

    from cycle_grid import runtime

    comparison.OUT, comparison.PLAN, comparison.PEAK = OUT, PLAN, PEAK
    runtime.check_sources(plan)
    assert runtime.torch.__version__ == plan["torch"]
    assert all((DATA / f"{split}.bin").stat().st_size == 2 * meta["tokens"] for split, meta in plan["data"].items())
    signal.signal(signal.SIGTERM, runtime.request_stop)
    if args.mode == "train":
        train_branch(args.name, plan, runtime)
    else:
        comparison.score(CASE, plan, runtime)


if __name__ == "__main__":
    main()
