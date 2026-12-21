"""One calibration fit over all snapshots from both seeds, then paired validation."""
import gc
import os
from pathlib import Path

import numpy as np
import torch
from audit import interval
from cim_fine.cim_select import Fits
from cycle_grid import runtime as rt
from q1_joint import atomic_json, digest, read


def compare(out, history, half, full, records):
    old = read(history / half / "result.json")
    base = read(history / full / "result.json")
    ref = np.array(read(history / full / "rows.json"))
    assert ref.shape == (4882,) and abs(ref.mean()-base["validation_nll"]) < 1e-10
    items = []
    for i, rec in enumerate(records):
        assert rec["config"] == dict(old["config"], key=f"seed{i}", seed=i)
        assert rec["config"]["data"] == base["config"]["data"]
        assert [s["role"] for s in rec["snapshots"]] == rec["config"]["stages"]
        for j, s in enumerate(rec["snapshots"], 1):
            assert s["anchor"] == j
            items.append((Path(rec["path"]), s, f"s{i}-{j}-{s['calib']['sha256']}"))
    n = old["config"]["epochs"]
    assert len(items) == 2*n and len(records) == 2
    # Only complete epochs produce snapshots. Two fractional starts can add up to one epoch.
    assert base["config"]["rows"] - 2*old["config"]["rows"] in (0, 1)
    assert base["config"]["epochs"] - 2*n in (0, 1)
    assert all(items[i][2].split("-")[-1] != items[i+n][2].split("-")[-1] for i in range(n))

    def load(i, split):
        path, s, _ = items[i]
        values = rt.read_snapshot(path, split, s)
        assert values.shape == ((2097152 if split == "calib" else 9998336),)
        assert abs(values.mean(dtype=np.float64) + s[split]["nll"]) < 1e-8
        return values

    fits = Fits(np.stack([load(i, "calib") for i in range(2*n)]),
                [x[2] for x in items], out / "fits")
    assert fits.backend == "cuda"
    sol = fits.fit(list(range(2*n)))
    weights = np.asarray(sol["weights"])
    assert sol["gap"] <= 1e-7 and weights.shape == (2*n,)
    assert weights.min() >= 0 and abs(weights.sum()-1) < 1e-9
    atomic_json(out / "selection.json", sol)
    print("JOINT CALIBRATION", sol["loss"], sol["gap"])
    del fits
    gc.collect()
    torch.cuda.empty_cache()

    mix = torch.zeros(9998336, device="cuda", dtype=torch.float64)
    for i, w in enumerate(weights):
        if w > 0:
            probs = torch.as_tensor(load(i, "val"), device="cuda", dtype=torch.float64).exp_()
            mix.add_(probs, alpha=float(w))
    losses = -mix.log().view(4882, 2048).mean(1).cpu().numpy()
    assert np.isfinite(losses).all()
    atomic_json(out / "rows.json", losses.tolist())
    change = losses - ref
    by_seed = weights.reshape(2, n)
    joint = dict(cal=sol["loss"], val=float(losses.mean()), delta=float(change.mean()),
                 ci95=interval(change, 32), active=int((weights>1e-10).sum()),
                 active_by_seed=(by_seed>1e-10).sum(axis=1).tolist(),
                 mass=by_seed.sum(axis=1).tolist(), gap=sol["gap"])
    result = dict(job=os.environ["SLURM_JOB_ID"], scorer=digest(__file__),
                  baseline=base["validation_nll"], baseline_cal=base["calibration_nll"],
                  baseline_job=base["job"], baseline_active=sum(base["active"].values()),
                  half_jobs=[r["snapshots"][-1]["job"] for r in records], joint=joint)
    atomic_json(out / "comparison.json", result)
    print("VERIFIED", result)
