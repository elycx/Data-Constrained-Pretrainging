"""Fit 30-snapshot shared-prefix ensembles from two separately shuffled 30-epoch paths."""
import math
from pathlib import Path
import sys

import numpy as np
import torch

from cim_common import atomic_json, digest
from cim_fine.cim_select import Fits
from cycle_grid import runtime
from cycle_start_transfer import read_json
from design import OUT


def members(trial, seed):
    dest = OUT / "trials" / trial
    cfg = read_json(dest / "trial.json")
    assert cfg["seed"] == seed
    source = Path(cfg.get("archive", dest / "cycle"))
    record = read_json(source / "complete.json")
    if cfg.get("macro"):
        eligible = [s for s in record["snapshots"] if s["role"] == "end" and s["trained_epochs"] <= 30]
        metric = "trained_epochs"
    else:
        eligible = [s for s in record["snapshots"] if s["cycle"] <= 30]
        metric = "cycle"
    assert len(eligible) >= 15
    selected = [eligible[math.ceil(j * len(eligible) / 15) - 1] for j in range(1, 16)]
    return [(source, s, f'{trial}@{s[metric]}') for s in selected]


def score_pair(left, right, dest):
    snaps = members(left, 0) + members(right, 1)
    ids = [name for _, _, name in snaps]
    calib = np.stack([runtime.read_snapshot(source, "calib", s) for source, s, _ in snaps])
    fitter = Fits(calib, ids, dest / "fit")
    assert fitter.backend == "cuda"
    solution = fitter.fit(list(range(30)))
    weights = solution["weights"]
    assert min(weights) >= 0 and math.isclose(sum(weights), 1, abs_tol=1e-10) and solution["gap"] <= 1e-7
    del fitter, calib
    mix = torch.zeros(snaps[0][1]["val"]["tokens"], device="cuda", dtype=torch.float64)
    for (source, s, _), w in zip(snaps, weights, strict=True):
        values = runtime.read_snapshot(source, "val", s)
        assert math.isclose(-values.mean(dtype=np.float64), s["val"]["nll"], abs_tol=1e-9)
        mix.add_(torch.as_tensor(values, device="cuda", dtype=torch.float64).exp(), alpha=w)
    nll = float(-mix.log().mean())
    assert math.isfinite(nll)
    return dict(seed0=left, seed1=right, validation_nll=nll, calibration_nll=solution["loss"],
                seed0_weight=sum(weights[:15]), weights=weights, members=ids, solver_gap=solution["gap"],
                trained_epochs=60, snapshots=30)


def main(trial):
    dest = OUT / "trials" / trial
    cfg = read_json(dest / "trial.json")
    assert cfg["source_sha256"] == digest(Path(__file__))
    runtime.check_sources(read_json(OUT / "plan.json"))
    rows = []
    for left, right in cfg["pairs"]:
        folder = dest / "pairs" / (left + "_" + right)
        result = folder / "result.json"
        if not result.exists():
            atomic_json(result, score_pair(left, right, folder))
        row = read_json(result)
        assert (row["seed0"], row["seed1"]) == (left, right)
        print(left, right, row["validation_nll"], flush=True)
        rows.append(row)
    atomic_json(dest / "audit_result.json", dict(scored=len(rows), pairs=cfg["pairs"]))


if __name__ == "__main__":
    main(sys.argv[1])
