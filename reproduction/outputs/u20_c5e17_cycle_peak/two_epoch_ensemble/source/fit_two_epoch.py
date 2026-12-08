"""Fit comparable full-grid and aligned cycle-end snapshot ensembles."""
import argparse
import math
from pathlib import Path

import numpy as np

import fit as fitting
import report as audit
from cim_common import atomic_json, digest, targets_at
from recipe import BATCHES, ENDS, HALF, PREFIX_STEPS, RECIPE, ROWS
from variants import MATCHED_INDICES, MATCHED_ROWS, OUT, PHASES, SPECS, SWEEP, fork_rows, rates

FLOOR_REFERENCE = SWEEP / "cycle_schedule_explore" / "floor_002"


def matched_score(phase, source):
    training_file = source / "complete.json"
    training = audit.load_json(training_file)
    snapshots = [training["snapshots"][i] for i in MATCHED_INDICES]
    assert [s["row"] for s in snapshots] == MATCHED_ROWS
    destination = OUT / phase / "matched" / "complete.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(training_sha256=digest(training_file), solver=fitting.SOLVER,
                    scorer_sha256=digest(Path(__file__)), rows=MATCHED_ROWS)
    if destination.exists():
        assert audit.load_json(destination)["manifest"] == manifest
        print("PRESERVE_MATCHED", phase, flush=True)
        return
    calib = audit.checked_arrays(snapshots, "calib")
    ids = [f"{phase}:s{s['index']:03d}" for s in snapshots]
    fits = fitting.ProgressFits(np.stack(calib), ids, destination.parent / "fits")
    assert fits.backend == "cpu"
    print("FIT_MATCHED", phase, len(snapshots), flush=True)
    path, _trace = fitting.cpu_greedy(fits, 4)
    weights = np.zeros((len(path), len(snapshots)), dtype=np.float64)
    for k, item in enumerate(path, 1):
        subset, fitted = item["subset"], item["weights"]
        assert len(set(subset)) == k and item["gap"] <= fitting.SOLVER["gap_tol"]
        weights[k-1, subset] = fitted
    assert (weights >= 0).all() and np.allclose(weights.sum(axis=1), 1., atol=1e-12, rtol=0.)
    calibration = audit.mixture_nll(calib, weights)
    validation = audit.mixture_nll(audit.checked_arrays(snapshots, "val"), weights)
    np.testing.assert_allclose(calibration, [r["loss"] for r in path], atol=1e-9, rtol=0.)
    assert (np.diff(calibration) <= 1e-7).all()
    results = [dict(k=k, actual_k=int(np.count_nonzero(w)), calibration_nll=float(c), validation_nll=float(v))
               for k, (w, c, v) in enumerate(zip(weights, calibration, validation, strict=True), 1)]
    atomic_json(destination, dict(manifest=manifest, candidates=snapshots, path=path, scores=results))
    print(f"COMPLETE_MATCHED {phase} k={len(results)} nll={validation[-1]:.8f}", flush=True)


def verify_training(phase, training):
    identity = training["identity"]
    prefix = audit.load_json(SWEEP / "prefix/complete.json")
    assert identity["common"] == prefix["identity"]["common"]
    assert identity["schedule"] == SPECS[phase] and identity["branch_start_rows"] == fork_rows(phase)
    assert identity["continuation_sha256"] == digest(Path(__file__).with_name("train_two_epoch.py"))
    assert identity["cycle_schedule_sha256"] == digest(Path(__file__).with_name("variants.py"))
    assert training["step"] == RECIPE["updates"] and training["rows"] == ROWS
    assert [s["row"] for s in training["snapshots"]] == ENDS
    ordinal, epoch_start = 0, HALF
    steps = audit.read_steps(OUT / phase, PREFIX_STEPS + 1, RECIPE["updates"])
    for index, record in enumerate(steps, PREFIX_STEPS):
        begin, end = BATCHES[index]
        epoch_end = ENDS[ordinal]
        lr, wd = rates(phase, index, end, epoch_start, epoch_end, ordinal)
        assert int(record["target_tokens"]) == targets_at(end) - targets_at(begin)
        assert math.isclose(float(record["lr_multiplier"]), lr, abs_tol=1e-13, rel_tol=0.)
        assert math.isclose(float(record["wd_multiplier"]), wd, abs_tol=1e-13, rel_tol=0.)
        if end == epoch_end:
            epoch_start = end
            ordinal += 1
    assert ordinal == len(ENDS)
    print("AUDITED_TRAINING", phase, len(steps), flush=True)


def score(phase):
    folder = OUT / phase
    training_file = folder / "complete.json"
    training = audit.load_json(training_file)
    verify_training(phase, training)
    matched_score(phase, folder)
    destination = folder / "ensemble_scores.json"
    manifest = dict(training_sha256=digest(training_file), rows=ENDS, solver=fitting.SOLVER)
    if destination.exists():
        assert audit.load_json(destination)["manifest"] == manifest
        print("PRESERVE_FULL", phase, flush=True)
        return
    peaks = {p: spec.get("peak", 1.) for p, spec in SPECS.items()}
    fitting.OUT, fitting.PEAKS = OUT, peaks
    audit.OUT, audit.PEAKS = OUT, peaks
    print("FIT_FULL", phase, len(ENDS), flush=True)
    fitting.fit(phase, workers=4)
    full = audit.audit_fits(phase, training)
    atomic_json(destination, dict(manifest=manifest, scores=full))
    print(f"COMPLETE_FULL {phase} k={len(full)} nll={full[-1]['validation_nll']:.8f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("reference", *(str(i) for i in range(len(PHASES)))))
    args = parser.parse_args()
    if args.phase == "reference":
        matched_score("floor_002", FLOOR_REFERENCE)
    else:
        score(PHASES[int(args.phase)])
