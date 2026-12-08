"""Report snapshot quality and mixture gains at the same compute and inference budgets."""
import argparse
import csv
import math
import runpy
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

import report as audit
from cim_common import atomic_json, digest
from cim_select import mixture_audit
from fit_two_epoch import FLOOR_REFERENCE
from recipe import ENDS, RECIPE
from variants import MATCHED_INDICES, MATCHED_ROWS, OUT, PHASES, SPECS, SWEEP

REFERENCE = "floor_002"
OLD = "plateau_decay_2epoch"
OLD_WD = "plateau_decay_2epoch_wd1"
ALL = ("original", REFERENCE, OLD, OLD_WD, *PHASES)
LABELS = {
    "original": "Original one-epoch schedule",
    REFERENCE: "One epoch, floor 0.02×",
    OLD: "One-epoch high hold + one-epoch decay",
    OLD_WD: "One-epoch high hold + one-epoch decay, flat WD in hold",
    "linear_2e": "Two-epoch linear decay",
    "hold_cool_2e": "Half-epoch holds at peak and floor",
    "pulse_2e": "Brief high peak, long cooldown",
    "reset_momentum_2e": "Reset first moments each cycle",
    "fork2_2e": "Two 16-epoch tails",
    "fork3_2e": "Three 10-epoch tails",
    "wd_decay_2e": "Two-epoch LR, WD decays to 0.2x",
    "wd_flat_2e": "Two-epoch LR, flat WD",
    "wd_rise_2e": "Two-epoch LR, WD rises to 1.8x",
    "wd_linear_2e": "Two-epoch linear LR and WD",
    "wd_linear_2e_floor_008": "Two-epoch LR floor 0.08 and linear WD",
}
POOL_ROWS = {"cycle_ends": MATCHED_ROWS, "all_epochs": ENDS}
DEST = OUT
EXTENDED = ()


def source(phase):
    if phase == REFERENCE:
        return FLOOR_REFERENCE
    if phase in EXTENDED:
        return DEST / phase
    return (OUT if phase in PHASES else SWEEP) / phase


def matched_input(phase):
    if phase in EXTENDED:
        return DEST / phase / "matched" / "complete.json"
    if phase in (*PHASES, REFERENCE):
        return OUT / phase / "matched" / "complete.json"
    root = SWEEP / (OLD if phase == "original" else phase)
    return root / "matched" / phase / "complete.json"


def full_input(phase):
    if phase in (*PHASES, REFERENCE):
        filename = source(phase) / "ensemble_scores.json"
        info = audit.load_json(filename)
        assert info["manifest"]["training_sha256"] == digest(source(phase) / "complete.json")
        return info["scores"]
    directory = SWEEP if phase == "original" else source(phase)
    with (directory / "ensemble_nll_by_k.csv").open() as f:
        return [r for r in csv.DictReader(f) if r["phase"] == phase and
                r.get("pool", "all_epoch_ends") == "all_epoch_ends"]


def derive(phase, pool, candidates, rows, fits):
    assert [s["row"] for s in candidates] == POOL_ROWS[pool], (phase, pool)
    assert len(rows) == len(fits) == len(candidates)
    first = float(rows[0]["validation_nll"])
    result = []
    for k, (row, fit) in enumerate(zip(rows, fits, strict=True), 1):
        assert k == int(row["k"]) == len(set(fit["subset"]))
        assert fit["gap"] <= fit["solver"]["gap_tol"]
        weights = fit["weights"]
        actual = sum(w > 0. for w in weights)
        assert actual == int(row["actual_k"]) and min(weights) >= 0 and abs(sum(weights) - 1.) < 1e-12
        val, cal = float(row["validation_nll"]), float(row["calibration_nll"])
        assert abs(cal - fit["loss"]) < 1e-9 and math.isfinite(val)
        weighted = sum(candidates[i]["val"]["nll"] * w for i,w in zip(fit["subset"], weights, strict=True))
        result.append(dict(pool=pool, phase=phase, schedule=LABELS[phase], k=k, actual_k=actual,
                           effective_k=1./sum(w*w for w in weights), calibration_nll=cal,
                           validation_nll=val, best_single_validation_nll=first,
                           ensemble_gain=first-val, weighted_single_validation_nll=weighted,
                           jensen_gain=weighted-val))
    return result


def pair_gain(one, two):
    a, b = (np.memmap(s["val"]["path"], dtype=np.float32, mode="r") for s in (one, two))
    assert len(a) == len(b) and len(a) > 0
    gain = 0.
    for start in range(0, len(a), 131072):
        stop = start + 131072
        diff = .5 * (a[start:stop].astype(np.float64) - b[start:stop])
        gain += (np.logaddexp(diff, -diff) - math.log(2.)).sum()
    return float(gain / len(a))


def pair_diagnostics(training):
    results = []
    for phase in ALL:
        spec = SPECS.get(phase, {})
        points = [training[phase]["snapshots"][i] for i in MATCHED_INDICES[:-1]]
        shared, tail, count = spec.get("shared", 0)//2, spec.get("tail", 36)//2, spec.get("branches",1)
        branches = [list(range(shared + b*tail, shared+(b+1)*tail)) for b in range(count)]
        pairs = [(i, j, "within_branch_adjacent") for branch in branches for i,j in zip(branch, branch[1:])]
        for left, right in combinations(branches, 2):
            pairs.extend((i, j, "equal_age_across_branches") for i,j in zip(left, right, strict=True))
        for i, j, kind in pairs:
            one, two = points[i], points[j]
            jensen = pair_gain(one, two)
            single = (one["val"]["nll"] + two["val"]["nll"]) / 2.
            results.append(dict(phase=phase, comparison=kind, first_row=one["row"], second_row=two["row"],
                                mean_single_validation_nll=single, equal_weight_jensen_gain=jensen,
                                equal_weight_validation_nll=single-jensen))
    return results


def paired_deltas(scores, inputs):
    intervals = []
    for pool, k in (("cycle_ends", 19), ("all_epochs", 19), ("all_epochs", 37)):
        arms = scores[pool]
        alternative = min(PHASES, key=lambda p: arms[p][k-1]["validation_nll"])
        cal = min(PHASES, key=lambda p: arms[p][k-1]["calibration_nll"])
        for phase in (REFERENCE, *dict.fromkeys((alternative, cal))):
            candidates, fit = inputs[pool][phase]
            model = fit[k-1]
            vals = mixture_audit(candidates, model["subset"], model["weights"])
            sums = np.array(vals["block_sums"])
            current_counts = np.array(vals["block_counts"])
            if phase == REFERENCE:
                base, counts = sums, current_counts
                rng = np.random.default_rng(726 + k)
                draws = rng.integers(0, len(counts), (5000, len(counts)))
                continue
            np.testing.assert_array_equal(counts, current_counts)
            diffs = sums - base
            delta = float(diffs.sum()/counts.sum())
            assert abs(delta - arms[phase][k-1]["delta_vs_1e_floor_002"]) < 1e-9
            dist = diffs[draws].sum(axis=1) / counts[draws].sum(axis=1)
            intervals.append(dict(pool=pool, k=k, phase=phase, delta=delta, block_tokens=int(max(counts)),
                                  interval_95=np.quantile(dist, (.025,.975)).tolist()))
    return intervals


def plot(scores):
    palette = plt.get_cmap("turbo")
    colors = {phase: palette(i / max(1, len(ALL) - 1)) for i, phase in enumerate(ALL)}
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.0), layout="constrained")
    for col, pool in enumerate(POOL_ROWS):
        count = len(POOL_ROWS[pool])
        for phase in ALL:
            rows = scores[pool][phase]
            label = LABELS[phase].replace(", flat WD in hold", " with flat WD")
            for row, metric in enumerate(("delta_vs_1e_floor_002", "jensen_gain")):
                axis = axes[row, col]
                axis.plot([r["k"] for r in rows], [r[metric] for r in rows], label=label,
                          color=colors[phase], linestyle="--" if phase not in PHASES else "-",
                          lw=2.1 if phase == REFERENCE else 1.5)
                axis.set(xlim=(1, count), xticks=sorted({k for k in (1, 4, 8, 12, 16, 19, 24, 32, count) if k <= count}))
        axes[0, col].set_title("19 positions aligned every two epochs" if col == 0 else "All 37 epoch-end positions")
        axes[1, col].set_xlabel("Snapshot budget k")
        for axis in axes[:, col]:
            audit.style(axis)
    axes[0,0].set_ylabel("Validation NLL change vs. one epoch, floor 0.02×")
    axes[1,0].set_ylabel("Weighted Jensen gain (nats)")
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", frameon=False, fontsize=8, ncol=3)
    for ext in ("pdf", "png"):
        fig.savefig(DEST / f"ensemble_comparison.{ext}", dpi=165, facecolor="white")
    plt.close(fig)


def main():
    prefix = audit.load_json(SWEEP / "prefix/complete.json")["identity"]["common"]
    scores, inputs = ({pool: {} for pool in POOL_ROWS} for _ in range(2))
    training = {}
    for phase in ALL:
        train_file = source(phase) / "complete.json"
        run = audit.load_json(train_file)
        training[phase] = run
        assert run["identity"]["common"] == prefix and run["step"] == RECIPE["updates"]
        full_fit = audit.load_json(source(phase) / "weighted_greedy.json")
        matched = audit.load_json(matched_input(phase))
        assert full_fit["manifest"]["training_sha256"] == digest(train_file)
        assert matched["manifest"]["training_sha256"] == digest(train_file)
        for pool, snaps, fits, rows in (("cycle_ends", matched["candidates"], matched["path"], matched["scores"]),
                                        ("all_epochs", run["snapshots"], full_fit["path"], full_input(phase))):
            scores[pool][phase] = derive(phase, pool, snaps, rows, fits)
            inputs[pool][phase] = (snaps, fits)
    for pool, arms in scores.items():
        for phase in ALL:
            for row, reference in zip(arms[phase], arms[REFERENCE], strict=True):
                row["delta_vs_1e_floor_002"] = row["validation_nll"] - reference["validation_nll"]
        print(pool, [(p, arms[p][-1]["validation_nll"]) for p in
                     sorted(arms, key=lambda p: arms[p][-1]["validation_nll"])], flush=True)
    table = [r for arms in scores.values() for rows in arms.values() for r in rows]
    audit.write_csv(DEST / "ensemble_nll_by_k.csv", table)
    plot(scores)
    pair_rows = pair_diagnostics(training)
    audit.write_csv(DEST / "pair_complementarity.csv", pair_rows)
    intervals = paired_deltas(scores, inputs)
    atomic_json(DEST / "comparison.json", dict(recipe=RECIPE, specs=SPECS, scores=scores, paired_intervals=intervals,
                calibration_rankings={pool: sorted(ALL, key=lambda p: arms[p][-1]["calibration_nll"])
                                      for pool, arms in scores.items()},
                pair_counts={p: sum(r["phase"] == p for r in pair_rows) for p in ALL}))
    print("COMPLETE_TWO_EPOCH_REPORT", DEST, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    if parser.parse_args().extended:
        DEST = OUT / "extended"
        extra = runpy.run_path(str(DEST / "source" / "variants.py"))["SPECS"]
        EXTENDED = tuple(extra)
        PHASES = (*PHASES, *EXTENDED)
        ALL = (*ALL, *EXTENDED)
        LABELS.update({key: spec["label"] for key, spec in extra.items()})
        SPECS.update(extra)
    main()
