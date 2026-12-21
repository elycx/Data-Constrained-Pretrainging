"""Compare post-fork allocations using the same prefix, 56 measured cycles, and fixed decode caps."""
from pathlib import Path
import math

import numpy as np
from cim_common import atomic_json, digest
from cim_fine.cim_select import Fits
from cycle_grid import runtime
from cycle_grid.score import greedy, validate_mixtures
from cycle_start_transfer import read_json

out = Path(__file__).resolve().parent
base = out.parent
plan = read_json(base / "plan.json")
runtime.check_sources(plan)
spec = plan["runs"]["shared-s0"]
snapshots = []
for seed in (0, 1):
    folder = base / f"shared-s{seed}/cycle"
    record = read_json(folder / "complete.json")
    assert record["identity"]["plan_sha256"] == digest(base / "plan.json")
    assert record["identity"]["data_seed"] == seed and record["identity"]["peak"] == 105
    assert [s["cycle"] for s in record["snapshots"]] == list(range(1,57))
    snapshots.extend(dict(s, seed=seed, folder=folder) for s in record["snapshots"])


def logp(_, split, snap):
    return runtime.read_snapshot(snap["folder"], split, snap)


calibration = np.stack([logp(None, "calib", s) for s in snapshots])
choices = []
for limits in ((56,0),(0,56),(42,14),(14,42),(28,28)):
    indices = [i for i,s in enumerate(snapshots) if s["cycle"] <= limits[s["seed"]]]
    assert len(indices) == 56
    ids = [f'{snapshots[i]["seed"]}-{snapshots[i]["cycle"]}' for i in indices]
    fits = Fits(calibration[indices], ids, out / f"fits_{limits[0]}_{limits[1]}")
    caps = [i//spec["decode_flops"] for i in plan["inference_budgets"]]
    chain = greedy(fits, len(ids), max(caps), lambda: False)
    del fits
    for budget, cap in zip(plan["inference_budgets"], caps, strict=True):
        fit = min(chain[:cap], key=lambda f:f["loss"])
        active = [(indices[i],w) for i,w in zip(fit["subset"],fit["weights"],strict=True) if w>0]
        subset,weights = zip(*active)
        assert math.isclose(sum(weights),1.0,abs_tol=1e-10)
        row = dict(cycles_by_seed=limits, I=budget, k=len(active), calibration_nll=fit["loss"])
        choices.append((row,subset,weights))
    print("Fitted",limits,flush=True)

val = validate_mixtures(None, choices, snapshots, logp, lambda: False)
rows = [dict(row, validation_nll=float(loss)) for (row,_,_),loss in zip(choices,val,strict=True)]
flops = spec["prefix_flops"] + 56*(snapshots[0]["row"]-spec["prefix_rows"])*spec["row_flops"]
atomic_json(out/"results.json",dict(postfork_cycles=56,train_flops=flops,plan_sha256=digest(base/"plan.json"),scores=rows))
