"""Score the native and equal-count snapshot pools, then compare transfer rules."""
import argparse
import math
from pathlib import Path

import numpy as np

from cim_common import atomic_json, digest
from cim_fine.cim_select import SOLVER, Fits, greedy
from cim_select import mixture_audit
from cycle_start_transfer import (
    ARMS, BASELINE, BUDGETS, DECODE_FLOPS, OUT, REFERENCE, read_json, recipe, write_csv,
)

ALL_ARMS = (*ARMS, REFERENCE)
POOLS = ("native", "matched")
MATCHED_COUNT = min(len(recipe(arm)[0]["cycle_ends"]) for arm in ALL_ARMS)


class ProgressFits(Fits):
    largest = 0

    def fit(self, subset):
        if len(subset) > self.largest:
            self.largest = len(subset)
            print(f"FITTING {self.folder.name} k={self.largest} candidates={len(self.ids)}", flush=True)
        return super().fit(subset)


def score(arm):
    folder = OUT / arm
    training_path = (BASELINE if arm == REFERENCE else folder) / "complete.json"
    spec, _ = recipe(arm)
    plan = read_json(OUT / "plan.json")
    training = read_json(training_path)
    snapshots = training["snapshots"]
    assert [s["row"] for s in snapshots] == spec["cycle_ends"]
    training_hash = digest(training_path)
    historical = None
    if arm == REFERENCE:
        fit_path = BASELINE / "weighted_greedy.json"
        assert digest(fit_path) == plan["reference_fit_sha256"]
        historical = read_json(fit_path)
        assert training_hash == plan["reference_training_sha256"] == historical["manifest"]["training_sha256"]
        assert historical["manifest"]["solver"] == SOLVER
    else:
        assert training["identity"]["recipe"] == spec and training["updates"] == spec["updates"]
        assert training["identity"]["data"] == plan["data"]
    manifest = dict(training_sha256=training_hash, plan_sha256=digest(OUT / "plan.json"), solver=SOLVER,
                    score_source_sha256=digest(Path(__file__)))
    destination = folder / "scores.json"
    if destination.exists():
        assert read_json(destination)["manifest"] == manifest
        print("PRESERVE_SCORE", arm, flush=True)
        return
    for snap in snapshots:
        for split in ("calib", "val"):
            meta = snap[split]
            path = Path(meta["path"])
            assert path.stat().st_size == meta["tokens"] * 4 and digest(path) == meta["sha256"], path

    results = []
    native = None
    for pool in POOLS:
        candidates = snapshots if pool == "native" else snapshots[-MATCHED_COUNT:]
        ids = [f"{arm}:s{s['index']:03d}" for s in candidates]
        cap = min(len(candidates), max(BUDGETS) // DECODE_FLOPS)
        if pool == "matched" and len(candidates) == len(snapshots):
            path = native
        elif pool == "native" and historical is not None:
            path = historical["path"]
        else:
            arrays = [np.memmap(s["calib"]["path"], dtype=np.float32, mode="r") for s in candidates]
            fits = ProgressFits(np.stack(arrays), ids, folder / f"{pool}_fits")
            path, trace = greedy(fits, cap)
            atomic_json(folder / f"{pool}_path.json", dict(path=path, trace=trace, ids=ids))
            del fits
        if pool == "native":
            native = path
        assert len(path) == cap
        audits = {}
        for inference in BUDGETS:
            kmax = min(len(candidates), inference // DECODE_FLOPS)
            eligible = path[:kmax]
            lowest = min(item["loss"] for item in eligible)
            chosen = next(item for item in eligible if item["loss"] <= lowest + 1e-6)
            assert chosen["gap"] <= SOLVER["gap_tol"]
            indices = chosen["subset"]
            assert chosen["ids"] == [(f"original:s{candidates[j]['index']:03d}"
                                       if pool == "native" and arm == REFERENCE else ids[j]) for j in indices]
            pairs = [(j, w) for j, w in zip(indices, chosen["weights"], strict=True) if w > 0]
            subset, weights = zip(*pairs, strict=True)
            assert math.isclose(sum(weights), 1., rel_tol=0., abs_tol=1e-12)
            key = (subset, weights)
            if key not in audits:
                audits[key] = {split: mixture_audit(candidates, subset, weights, split)
                               for split in ("calib", "val")}
            audit = audits[key]
            assert abs(audit["calib"]["nll"] - chosen["loss"]) < 1e-9
            actual = len(subset) * DECODE_FLOPS
            assert actual <= inference
            results.append(dict(arm=arm, p=spec["p"], R=spec["R"], transfer_epochs=spec["transfer_epochs"],
                                pool=pool, inference_budget=inference, candidates=len(candidates),
                                kmax=kmax, k=len(subset), actual_inference_flops=actual,
                                calibration_nll=audit["calib"]["nll"], validation_nll=audit["val"]["nll"],
                                calibration_gap=chosen["gap"], audit=audit,
                                members=[dict(index=candidates[j]["index"], epoch=candidates[j]["epoch"], weight=w)
                                         for j, w in pairs]))
        print("COMPLETE_POOL", arm, pool, len(candidates), cap, flush=True)
    atomic_json(destination, dict(manifest=manifest, scores=results))
    print("COMPLETE_SCORE", arm, flush=True)


def compare(trial, control, draws, counts):
    a, b = trial["audit"]["val"], control["audit"]["val"]
    assert a["block_counts"] == b["block_counts"] == counts.tolist()
    delta = np.array(a["block_sums"]) - np.array(b["block_sums"])
    nll = float(delta.sum() / counts.sum())
    assert abs(nll - (trial["validation_nll"] - control["validation_nll"])) < 1e-9
    boot = delta[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.quantile(boot, (.025, .975))
    return dict(calibration_delta=trial["calibration_nll"] - control["calibration_nll"],
                validation_delta=nll, ci95_low=float(lo), ci95_high=float(hi))


def report():
    results = [row for arm in ALL_ARMS for row in read_json(OUT / arm / "scores.json")["scores"]]
    grid = {(r["pool"], r["inference_budget"], r["arm"]): r for r in results}
    assert len(grid) == len(ALL_ARMS) * len(POOLS) * len(BUDGETS)
    counts = np.array(results[0]["audit"]["val"]["block_counts"])
    draws = np.random.default_rng(0).integers(0, len(counts), size=(2000, len(counts)))
    comparisons, winners = [], []
    for pool in POOLS:
        for inference in BUDGETS:
            rows = {arm: grid[pool, inference, arm] for arm in ALL_ARMS}
            reference = rows[REFERENCE]
            for p in (30, 70):
                arm, control = f"p{p}_prefix", f"p{p}_total"
                comparisons.append(dict(pool=pool, inference_budget=inference, p=p / 100,
                                        trial=arm, control=control,
                                        **compare(rows[arm], rows[control], draws, counts)))
            for rule in ("total", "prefix"):
                choices = (rows[f"p30_{rule}"], reference, rows[f"p70_{rule}"])
                winner = min(choices, key=lambda row: row["calibration_nll"])
                winners.append(dict(pool=pool, inference_budget=inference, transfer=rule,
                                    chosen_arm=winner["arm"], p=winner["p"], k=winner["k"],
                                    calibration_nll=winner["calibration_nll"],
                                    validation_nll=winner["validation_nll"],
                                    **compare(winner, reference, draws, counts)))
    compact = [{k: v for k, v in row.items() if k not in ("audit", "members")} for row in results]
    write_csv(OUT / "comparison.csv", compact)
    write_csv(OUT / "transfer_deltas.csv", comparisons)
    write_csv(OUT / "winners.csv", winners)
    atomic_json(OUT / "summary.json", dict(results=results, transfer_comparisons=comparisons, winners=winners,
                bootstrap=dict(replicates=len(draws), block_tokens=32768,
                               scope="paired validation blocks, conditional on trained seed and calibration fit"),
                sources={arm: digest(OUT / arm / "scores.json") for arm in ALL_ARMS}))
    print("COMPLETE_REPORT", len(results), "scores,", len(comparisons), "paired comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("score", "report"))
    parser.add_argument("arm", choices=ALL_ARMS, nargs="?")
    args = parser.parse_args()
    if args.command == "score":
        score(args.arm)
    else:
        report()
