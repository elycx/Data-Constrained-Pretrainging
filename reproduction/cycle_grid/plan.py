"""Freeze the training and inference grid and the available prefix checkpoint."""
import csv
import math
import os
from pathlib import Path

from cim_common import DATA, E, ROOT, U, atomic_json, digest, targets_at
from cycle_budget_1e18 import model
from cycle_compute_curve import training_hparams
from cycle_start_transfer import read_json

VARIANT = os.getenv("CYCLE_GRID_VARIANT", "full")
assert VARIANT in {"full", "compact", "peak_sweep", "c3e18"}
PEAK_SWEEP = VARIANT == "peak_sweep"
C3E18 = VARIANT == "c3e18"
OUTPUTS = ROOT / "reproduction/outputs"
COMPACT_OUT = OUTPUTS / "u20_cycle_grid_c1e18_c2e18_peak110"
OUT = {
    "full": OUTPUTS / "u20_cycle_grid_c1e18_c2e18_c4e18",
    "compact": COMPACT_OUT,
    "peak_sweep": OUTPUTS / "u20_cycle_grid_d10d12_c1e18_c2e18_peak_sweep",
    "c3e18": OUTPUTS / "u20_cycle_grid_d12d14_c3e18_peak105",
}[VARIANT]
PLAN = OUT / "plan.json"
GATE = OUT / "gpu_gate.json"
DEPTHS = {"full": (9, 10, 11, 12), "compact": (9, 10, 11), "peak_sweep": (10, 11, 12),
          "c3e18": (12, 13, 14)}[VARIANT]
TARGETS = tuple(n * 10**16 for n in {"full": (55, 70, 90, 135, 180),
                                     "c3e18": (70, 110, 150)}.get(VARIANT, (55, 70, 90)))
BUDGETS = tuple(n * 10**18 for n in {"full": (1, 2, 4), "c3e18": (3,)}.get(VARIANT, (1, 2)))
PEAKS = {"full": (100, 105, 110), "compact": (110,), "peak_sweep": (105, 110, 115),
         "c3e18": (105,)}[VARIANT]
INFERENCE = tuple(n * 10**8 for n in (12, 24, 48, 72, 96, 144))
BASE_PREFIX = ROOT / "reproduction/outputs/u20_d9_c2e18_cycle_m_comparison/peak_wd_probe"
METHOD = "Fully corrective forward greedy: largest calibration NLL directional improvement over all eligible snapshots, then simplex-refit all selected weights."


def write_csv(path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def configuration(depth, target):
    arch = model(depth)
    row_flops = arch["row_flops"]
    epoch_flops = E * row_flops
    epochs = round(target / epoch_flops)
    if C3E18:
        # Keep the rounded endpoints within the requested compute interval.
        minimum = (TARGETS[0] + epoch_flops - 1) // epoch_flops
        maximum = TARGETS[-1] // epoch_flops
        epochs = max(minimum, min(epochs, maximum))
    start = epochs * E
    budgets = []
    for budget in BUDGETS:
        rows = budget // row_flops
        cycles = (rows - start) // E
        if cycles > 0:
            budgets.append(dict(budget=budget, rows=rows, train_flops=rows*row_flops, cycles=cycles))
    assert budgets[-1]["budget"] == BUDGETS[-1]
    return dict(**arch, name=f"d{depth}-r{epochs}", target_prefix_flops=target, U=U,
                seed=0, M=1, prefix_epochs=epochs, prefix_rows=start, prefix_flops=start*row_flops,
                transfer_epochs=2*epochs, warmup_updates=max(1, min(200, (2*math.ceil(start/240))//10)),
                budgets=budgets, **training_hparams(arch["N"], 2*epochs))


def rates(group, update, end_row, peak):
    if update <= group["warmup_updates"]:
        factor = update / group["warmup_updates"]
        return factor, factor
    if end_row <= group["prefix_rows"]:
        return 1., 1.
    fraction = ((end_row - group["prefix_rows"] - 1) % E + 1) / E
    return 1. - .92*fraction + (peak/100 - 1.)*(1. - fraction), .7 + .3*fraction


def original_prefix(same):
    checkpoint = BASE_PREFIX / "prefix.pt"
    prior = read_json(BASE_PREFIX / "plan.json")
    control = read_json(BASE_PREFIX / "wd_00/complete.json")
    old = prior["original"]["spec"]
    for key in ("depth", "N", "U", "seed", "prefix_rows", "transfer_epochs", "lr_multiplier", "wd", "warmup_updates"):
        assert same[key] == old[key], key
    return dict(path=str(checkpoint), size=checkpoint.stat().st_size,
        sha256=control["identity"]["prefix_sha256"],
        identity=dict({k:v for k,v in control["identity"].items() if k not in {"percent", "prefix_sha256"}}, stage="prefix"),
        completed=prior["prefix_updates"])


def reuse_compact_branches(groups, data, sources):
    old_plan_file = COMPACT_OUT / "plan.json"
    old_plan = read_json(old_plan_file)
    old_plan_hash = digest(old_plan_file)
    assert old_plan["data"] == data and old_plan["source_sha256"] == sources
    assert old_plan["training_budgets"] == list(BUDGETS) and old_plan["inference_budgets"] == list(INFERENCE)
    assert old_plan["selection"] == METHOD and old_plan["peaks"] == [110]
    old_launch = read_json(COMPACT_OUT / "launch.json")
    assert old_launch["plan_sha256"] == old_plan_hash
    workers = old_launch["worker_source_sha256"]
    assert workers["reproduction/cycle_grid/score.py"] == digest(Path(__file__).with_name("score.py"))
    originals = {group["name"]: group for group in old_plan["groups"] if group["depth"] in DEPTHS}
    for group in groups:
        if group["name"] not in originals:
            continue
        assert group == originals[group["name"]]
        source = COMPACT_OUT / group["name"] / "peak_110"
        train_file, scores_file = source / "complete.json", source / "scores.json"
        train, scores = read_json(train_file), read_json(scores_file)
        train_hash = digest(train_file)
        assert train["identity"]["plan_sha256"] == old_plan_hash
        assert train["identity"]["group"] == group["name"] and train["identity"]["peak"] == 110
        assert train["identity"]["runtime_sha256"] == workers["reproduction/cycle_grid/runtime.py"]
        assert scores["train_sha256"] == train_hash and scores["scorer_sha256"] == workers["reproduction/cycle_grid/score.py"]
        assert len(scores["scores"]) == len(BUDGETS)*len(INFERENCE)
        group["reused_peaks"] = {"110": dict(source=str(source.relative_to(ROOT)), plan_sha256=old_plan_hash,
                                            train_sha256=train_hash, scores_sha256=digest(scores_file))}
    assert sum(len(g.get("reused_peaks", {})) for g in groups) == 6


def materialize_reused_branches(groups):
    for group in groups:
        for peak, record in group.get("reused_peaks", {}).items():
            source = ROOT / record["source"]
            target = OUT / group["name"] / f"peak_{peak}"
            target.mkdir(parents=True, exist_ok=True)
            for filename, key in (("complete.json", "train_sha256"), ("scores.json", "scores_sha256")):
                original, copy = source / filename, target / filename
                assert digest(original) == record[key]
                if not copy.exists():
                    pending = copy.with_suffix(".tmp")
                    pending.write_bytes(original.read_bytes())
                    pending.replace(copy)
                assert digest(copy) == record[key]


def freeze_plan():
    data = read_json(DATA.parent / "data_manifest.json")
    for split, meta in data.items():
        path = DATA / f"{split}.bin"
        assert path.stat().st_size == 2*meta["tokens"] and digest(path) == meta["sha256"]
    groups = [configuration(d, c) for c in TARGETS for d in DEPTHS]
    sources = {str(path.relative_to(ROOT)): digest(path) for path in (
        ROOT/"upstream/train.py", ROOT/"reproduction/cim_high/cim_train.py", ROOT/"reproduction/cim_common.py",
        ROOT/"reproduction/cycle_budget_followup.py", ROOT/"reproduction/cim_fine/cim_select.py",
        ROOT/"reproduction/cycle_budget_1e18.py", ROOT/"reproduction/cycle_compute_curve.py")}
    if PEAK_SWEEP:
        assert all(len(group["budgets"]) == len(BUDGETS) for group in groups)
        reuse_compact_branches(groups, data, sources)
    elif VARIANT in {"full", "compact"}:
        groups[0]["reuse_prefix"] = original_prefix(groups[0])
    unique = sum((0 if g.get("reuse_prefix") else g["prefix_flops"])
                 + (len(PEAKS)-len(g.get("reused_peaks", {})))*(g["budgets"][-1]["train_flops"]-g["prefix_flops"])
                 for g in groups)
    plan = dict(groups=groups, training_budgets=list(BUDGETS), peaks=list(PEAKS), inference_budgets=list(INFERENCE),
                data=data, source_sha256=sources, unique_train_flops=unique, selection=METHOD,
                storage="Lossless zstd-compressed float32 log probabilities retained until branch scoring succeeds.")
    if PLAN.exists():
        assert read_json(PLAN) == plan
    else:
        atomic_json(PLAN, plan)
    materialize_reused_branches(groups)
    grid = [dict(group=g["name"], depth=g["depth"], N=g["N"], C_prime=g["prefix_flops"],
                 prefix_epochs=g["prefix_epochs"], R_for_transfer=g["transfer_epochs"], peak=peak/100,
                 C=b["budget"], actual_train_flops=b["train_flops"], total_epochs=targets_at(b["rows"])/U,
                 complete_cycles=b["cycles"]) for g in groups for peak in PEAKS for b in g["budgets"]]
    assert len(grid) == {"full": 156, "compact": 18, "peak_sweep": 54, "c3e18": 9}[VARIANT]
    write_csv(OUT / "planned_grid.csv", grid)
    print("PLAN", len(groups), len(grid), unique, flush=True)
    return plan
