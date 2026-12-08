"""Compare completed peak trials to the frozen equal-compute controls."""
import csv
import hashlib
import json
import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
BASE_REPORT = OUT.parent / "extended" / "comparison.json"
CONTROL = "linear_2e"
REFERENCE = "floor_002"
POOLS = {"cycle_ends": 19, "all_epochs": 37}
ARMS = ("linear_peak_120", "linear_peak_150", "linear_peak_200")


def load(path):
    return json.loads(path.read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_arm(phase, pool, source, snapshots, fits):
    n = POOLS[pool]
    assert len(source) == len(fits) == len(snapshots) == n
    rows = []
    for k, (row, fit) in enumerate(zip(source, fits, strict=True), 1):
        assert int(row["k"]) == k == len(set(fit["subset"]))
        weights = fit["weights"]
        assert len(weights) == k and min(weights) >= 0 and abs(sum(weights) - 1.) <= 1e-12
        assert fit["gap"] <= fit["solver"]["gap_tol"]
        val, cal = row["validation_nll"], row["calibration_nll"]
        assert math.isfinite(val) and math.isfinite(cal) and abs(cal - fit["loss"]) < 1e-9
        actual = sum(w > 0. for w in weights)
        assert actual == int(row["actual_k"])
        mean_member = sum(w * snapshots[i]["val"]["nll"] for i,w in zip(fit["subset"],weights,strict=True))
        rows.append(dict(pool=pool, phase=phase, k=k, actual_k=actual,
                         effective_k=1. / sum(w*w for w in weights),
                         calibration_nll=cal, validation_nll=val,
                         best_single_validation_nll=source[0]["validation_nll"],
                         ensemble_gain=source[0]["validation_nll"]-val,
                         weighted_single_validation_nll=mean_member, jensen_gain=mean_member-val))
    return rows


def main():
    old = load(BASE_REPORT)
    plan = load(OUT / "schedule_plan.json")
    receipt = plan["expansion_gate"]
    scores = {pool: {p: old["scores"][pool][p] for p in (CONTROL, REFERENCE)} for pool in POOLS}
    complete = []
    for phase in ARMS:
        folder = OUT / phase
        source = folder / "ensemble_scores.json"
        if not source.exists():
            continue
        train_path = folder / "complete.json"
        train = load(train_path)
        digest = sha256(train_path)
        assert train["identity"]["common"]["recipe"] == old["recipe"]
        assert train["identity"]["schedule"] == plan[phase]["spec"]
        full = load(source)
        full_fit = load(folder / "weighted_greedy.json")
        match = load(folder / "matched" / "complete.json")
        assert all(r["manifest"]["training_sha256"] == digest for r in (full, full_fit, match))
        scores["all_epochs"][phase] = summarize_arm(phase, "all_epochs", full["scores"],
                                                   train["snapshots"], full_fit["path"])
        scores["cycle_ends"][phase] = summarize_arm(phase, "cycle_ends", match["scores"],
                                                   match["candidates"], match["path"])
        complete.append(phase)
    assert ARMS[0] in complete
    chosen = scores["all_epochs"][ARMS[0]][receipt["k"]-1]
    base = scores["all_epochs"][CONTROL][receipt["k"]-1]
    improvement = base[receipt["metric"]] - chosen[receipt["metric"]]
    gate = dict(**receipt, measured_improvement_nats=improvement,
                passed=improvement >= receipt["improvement_nats_at_least"])
    CSV_FIELDS = ("pool", "phase", "k", "actual_k", "effective_k", "calibration_nll", "validation_nll",
                  "best_single_validation_nll", "ensemble_gain", "weighted_single_validation_nll", "jensen_gain",
                  "delta_validation_vs_linear_2e", "delta_calibration_vs_linear_2e")
    table = []
    for pool in POOLS:
        for phase, path in scores[pool].items():
            for row, ref in zip(path, scores[pool][CONTROL], strict=True):
                result = dict(row, delta_validation_vs_linear_2e=row["validation_nll"]-ref["validation_nll"],
                              delta_calibration_vs_linear_2e=row["calibration_nll"]-ref["calibration_nll"])
                table.append(result)
    csv_temp = OUT / "ensemble_nll_by_k.tmp"
    with csv_temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(table)
    csv_temp.replace(OUT / "ensemble_nll_by_k.csv")
    json_temp = OUT / "comparison.tmp"
    json_temp.write_text(json.dumps(dict(recipe=old["recipe"], requested_plan=plan, completed=complete,
                                         gate=gate, scores=scores), indent=2) + "\n")
    json_temp.replace(OUT / "comparison.json")
    print(json.dumps(gate))
    for pool, n in POOLS.items():
        for phase, path in scores[pool].items():
            print(pool, phase, [(k, round(path[k-1]["validation_nll"], 8)) for k in (1, 8, 16, n)])


if __name__ == "__main__":
    main()
