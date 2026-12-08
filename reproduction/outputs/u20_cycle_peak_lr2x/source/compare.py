"""Compare the raised cycle peak with its original seed-0 trajectory."""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib
import numpy as np

from cim_common import BASE, ROOT, U, digest, schedule, targets_at
from cim_select import Fits, atomic_json, greedy, mixture_audit

matplotlib.use("Agg")
from matplotlib import pyplot as plt

EXPERIMENT = Path(__file__).resolve().parents[1]
RUN_ID = "d8_B200000000000000000_s0"
ORIGINAL = BASE / "runs" / RUN_ID
OLD_SELECTION = BASE / "selection/C200000000000000000_M1_d8"
BASELINE_LOG = ROOT / "slurm-31181_1.out"

PROGRESS = re.compile(
    r"update=(\d+)/\d+ rows=(\d+)/\d+ R=[\d.]+ train_nll=([\d.]+)"
)


def read_json(path):
    return json.loads(path.read_text())


def training_curve(path):
    return {
        int(update): (int(row), float(nll))
        for update, row, nll in PROGRESS.findall(path.read_text())
    }


def read_split(snapshot, split):
    info = snapshot[split]
    path = Path(info["path"])
    assert path.stat().st_size == info["tokens"] * 4
    assert digest(path) == info["sha256"], path
    logp = np.memmap(path, dtype=np.float32, mode="r")
    assert np.isfinite(logp).all(), path
    return logp


def paired_validation_delta(old, new):
    assert new["block_counts"] == old["block_counts"]
    counts = np.asarray(old["block_counts"])
    diffs = np.asarray(new["block_sums"]) - np.asarray(old["block_sums"])
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(counts), size=(5_000, len(counts)))
    return dict(
        delta_nats=float(diffs.sum() / counts.sum()),
        bootstrap_95_percent=np.quantile(
            diffs[draws].sum(axis=1) / counts[draws].sum(axis=1), [.025, .975]
        ).tolist(),
    )


def ensemble_audits(snapshots, path):
    audits = []
    for fit in path:
        subset, weights = fit["subset"], fit["weights"]
        calib = mixture_audit(snapshots, subset, weights, "calib")
        assert abs(calib["nll"] - fit["loss"]) < 1e-9
        validation = mixture_audit(snapshots, subset, weights)
        audits.append(dict(
            requested_k=len(subset),
            actual_k=sum(w > 0 for w in weights),
            calibration_nll=calib["nll"],
            validation_nll=validation["nll"],
            epochs=[snapshots[i]["epoch"] for i in subset],
            weights=weights,
            validation=validation,
        ))
    return audits


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(train, snapshots, ensembles, cycle_start):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), layout="constrained")
    for label, name, color in [
        ("Original peak", "original", "#2673a8"),
        ("2× peak", "double", "#c4572e"),
    ]:
        axes[0].plot([p["epoch"] for p in train], [p[name] for p in train],
                     label=label, color=color, linewidth=1.4)
        axes[1].plot([p["epoch"] for p in snapshots], [p[f"{name}_val"] for p in snapshots],
                     color=color, marker="o", markersize=3)
        axes[2].plot([p["requested_k"] for p in ensembles], [p[name] for p in ensembles],
                     color=color, marker="o", markersize=3)
    axes[0].axvline(cycle_start, color="0.5", linestyle="--", linewidth=1)
    axes[0].legend(frameon=False)
    axes[0].set(xlabel="Epochs", ylabel="Training batch NLL (nats)")
    axes[1].set(xlabel="Epochs", ylabel="Snapshot validation NLL (nats)")
    axes[2].set(xlabel="Snapshot count on greedy path", ylabel="Ensemble validation NLL (nats)",
                xticks=[1, 2, 4, 9, 15])
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(EXPERIMENT / "comparison.png", dpi=160)
    plt.close(fig)


def compare(log):
    baseline = read_json(ORIGINAL / "complete.json")
    trial = read_json(EXPERIMENT / "run/complete.json")
    for key in ("run", "data_manifest", "attention_backend"):
        assert baseline["identity"][key] == trial["identity"][key]
    assert trial["identity"]["cycle_peak_lr_scale"] == 2
    for key in ("updates", "rows", "training_target_tokens", "R"):
        assert baseline[key] == trial[key]
    old_snaps, new_snaps = baseline["snapshots"], trial["snapshots"]
    half, ends, _ = schedule(trial["rows"])
    assert [s["row"] for s in old_snaps] == [s["row"] for s in new_snaps] == ends
    snapshot_rows, new_calib = [], []
    for old, new in zip(old_snaps, new_snaps, strict=True):
        for key in ("index", "row", "epoch", "update"):
            assert old[key] == new[key]
        row = dict(snapshot=new["index"], epoch=new["epoch"], update=new["update"])
        for split in ("calib", "val"):
            x, y = read_split(old, split), read_split(new, split)
            assert len(x) == len(y)
            row[f"original_{split}"] = float(-x.mean(dtype=np.float64))
            row[f"double_{split}"] = float(-y.mean(dtype=np.float64))
            row[f"delta_{split}"] = row[f"double_{split}"] - row[f"original_{split}"]
            if split == "calib":
                new_calib.append(y)
        snapshot_rows.append(row)
    write_csv(EXPERIMENT / "snapshots.csv", snapshot_rows)
    print("Verified all snapshot caches and wrote matched single-snapshot scores.", flush=True)

    old_train, new_train = training_curve(BASELINE_LOG), training_curve(log)
    assert old_train.keys() == new_train.keys() and max(new_train) == trial["updates"]
    train_rows = []
    for update in sorted(new_train):
        old_row, old_nll = old_train[update]
        new_row, new_nll = new_train[update]
        assert old_row == new_row
        train_rows.append(dict(update=update, epoch=targets_at(new_row) / U,
                               original=old_nll, double=new_nll, delta=new_nll - old_nll))
    write_csv(EXPERIMENT / "training.csv", train_rows)

    old_path = read_json(OLD_SELECTION / "native_greedy_path.json")["path"]
    ids = [f"{RUN_ID}:peak2x:s{s['index']:03d}" for s in new_snaps]
    fits = Fits(np.stack(new_calib), ids, EXPERIMENT / "fits")
    new_path, trace = greedy(fits, len(new_snaps))
    atomic_json(EXPERIMENT / "greedy_path.json", dict(path=new_path, trace=trace))
    old_scores = ensemble_audits(old_snaps, old_path)
    new_scores = ensemble_audits(new_snaps, new_path)
    ensemble_rows, budgets = [], []
    for old, new in zip(old_scores, new_scores, strict=True):
        assert old["requested_k"] == new["requested_k"]
        ensemble_rows.append(dict(
            requested_k=new["requested_k"],
            original_k=old["actual_k"], double_k=new["actual_k"],
            original=old["validation_nll"], double=new["validation_nll"],
            delta=new["validation_nll"] - old["validation_nll"],
        ))
    old_results = read_json(OLD_SELECTION / "complete.json")["results"]
    for result in old_results:
        if result["pool"] != "native" or result["method"] != "weighted_greedy":
            continue
        picked = []
        for scores in (old_scores, new_scores):
            eligible = scores[:result["kmax"]]
            lowest = min(p["calibration_nll"] for p in eligible)
            picked.append(next(p for p in eligible if p["calibration_nll"] <= lowest + 1e-6))
        old, new = picked
        assert abs(old["validation_nll"] - result["validation_nll"]) < 1e-9
        budgets.append(dict(
            inference_flops_per_token=result["I"], kmax=result["kmax"],
            original={k: v for k, v in old.items() if k != "validation"},
            double={k: v for k, v in new.items() if k != "validation"},
            **paired_validation_delta(old["validation"], new["validation"]),
        ))
    final_old = mixture_audit(old_snaps, [len(old_snaps) - 1], [1.])
    final_new = mixture_audit(new_snaps, [len(new_snaps) - 1], [1.])
    pre_cycle = [p["delta"] for p in train_rows if p["epoch"] <= targets_at(half) / U]
    summary = dict(
        run=trial["identity"]["run"],
        original_historical_log=str(BASELINE_LOG),
        trial_log=str(log),
        cycle_start_epoch=targets_at(half) / U,
        pre_cycle_train_max_absolute_delta=max(map(abs, pre_cycle)),
        final_snapshot=dict(**snapshot_rows[-1], **paired_validation_delta(final_old, final_new)),
        calibration_selected_single=dict(
            original=old_scores[0]["validation_nll"], double=new_scores[0]["validation_nll"],
            original_epoch=old_scores[0]["epochs"][0], double_epoch=new_scores[0]["epochs"][0],
            **paired_validation_delta(old_scores[0]["validation"], new_scores[0]["validation"]),
        ),
        inference_budget_results=budgets,
        positive_validation_delta_snapshots=sum(p["delta_val"] > 0 for p in snapshot_rows),
    )
    write_csv(EXPERIMENT / "ensembles.csv", ensemble_rows)
    plot(train_rows, snapshot_rows, ensemble_rows, summary["cycle_start_epoch"])
    atomic_json(EXPERIMENT / "comparison.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-log", type=Path, required=True)
    compare(parser.parse_args().training_log.resolve())
