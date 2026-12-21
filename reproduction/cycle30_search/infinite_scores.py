"""Uncapped snapshot ensembles on the saved 60-epoch M=1 and 30+30 M=2 runs."""
import csv
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from cim_fine.cim_select import Fits, atomic_json
from curve_scores import load_array
from design import OUT

DEST = OUT / "validation_curves" / "infinite"
TRIALS = OUT / "trials"


def read(path):
    return json.loads(path.read_text())


def members(trial, stop):
    cfg = read(TRIALS / trial / "trial.json")
    folder = Path(cfg.get("archive", TRIALS / trial / "cycle"))
    points = read(folder / "complete.json")["snapshots"]
    eligible = []
    for s in points:
        epoch = s.get("trained_epochs", s.get("cycle"))
        if epoch <= stop and s.get("role", "end") == "end":
            eligible.append((folder, s, f"{trial}@{epoch}"))
    assert eligible
    return eligible


def evaluate(task):
    trials, cost = task
    stem = "__".join(trials)
    dest = DEST / "scores" / stem / f"e{cost}.json"
    if dest.exists():
        return read(dest)
    points = [point for t in trials for point in members(t, cost // len(trials))]
    ids = [p[2] for p in points]
    fitter = Fits(np.stack([load_array(d, s, "calib") for d, s, _ in points]),
                  ids, DEST / "fits" / stem)
    assert fitter.backend == "cpu"
    sol = fitter.fit(list(range(len(ids))))
    del fitter
    w = sol["weights"]
    assert min(w) >= 0 and math.isclose(sum(w), 1, abs_tol=1e-9) and sol["gap"] <= 1e-7
    probabilities = np.zeros(points[0][1]["val"]["tokens"], dtype=np.float64)
    for weight, (folder, s, _) in zip(w, points, strict=True):
        if weight:
            probabilities += weight * np.exp(load_array(folder, s, "val"), dtype=np.float64)
    val_nll = -float(np.log(probabilities).mean())
    assert math.isfinite(val_nll)
    out = dict(trials=trials, cost=cost, k=len(ids), members=ids, weights=w, gap=sol["gap"],
               calibration_nll=sol["loss"], validation_nll=val_nll)
    atomic_json(dest, out)
    print(stem, cost, len(ids), round(val_nll, 7), flush=True)
    return out


def main():
    singles = [(p.parent.name,) for p in sorted(TRIALS.glob("m0-*-e60/macro_result.json"))]
    with (OUT / "m2_comparison.csv").open() as f:
        pairs = [(row["seed0"], row["seed1"]) for row in csv.DictReader(f)]
    assert len(singles) == 11 and len(set(pairs)) == 105
    with ProcessPoolExecutor(max_workers=int(os.environ.get("SCORE_WORKERS", "6"))) as pool:
        results = list(pool.map(evaluate, [(t, 60) for t in singles + pairs]))
        leaders = [min((r for r in results if len(r["trials"]) == m),
                       key=lambda r:r["calibration_nll"]) for m in (1, 2)]
        selected = list(dict.fromkeys([("m0-03-e60",), ("s0-b04e9b9738b157","s1-b04e9b9738b157"),
                                       *(tuple(r["trials"]) for r in leaders)]))
        list(pool.map(evaluate, [(t, n) for t in selected for n in (4,8,12,20,30,40,50)]))
    atomic_json(DEST / "complete.json", dict(leaders=[r["trials"] for r in leaders],
                                            curves=selected, singles=len(singles), pairs=len(pairs)))


if __name__ == "__main__":
    main()
