"""Diagnose the C2 proxy and C3 checkpoint-fork results using archived predictions."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from cim_common import atomic_json
from cycle_budget_d9_high_inference import catalog, joint_fit
from cycle_grid.runtime import read_snapshot
from cycle_start_transfer import read_json

OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parent
CAPS = {3: 1_200_000_000, 13: 4_800_000_000, 40: 14_400_000_000}


def raw_snapshot(split, snap):
    meta = snap[split]
    raw = Path(meta["path"]).read_bytes()
    assert len(raw) == meta["tokens"]*4 and hashlib.sha256(raw).hexdigest() == meta["sha256"]
    return np.frombuffer(raw, dtype=np.float32)


def score_mixture(snaps, subset, weights, read):
    mix = np.zeros(snaps[0]["val"]["tokens"])
    for index, weight in zip(subset, weights, strict=True):
        mix += weight*np.exp(read(index), dtype=np.float64)
    single = sum(w*snaps[i]["val"]["nll"] for i, w in zip(subset, weights, strict=True))
    nll = float(-np.log(mix).mean())
    return dict(validation_nll=nll, weighted_member_nll=single, ensemble_gain=single-nll)


def single_branch(seed):
    folder = EXPERIMENT / f"shared-s{seed}/cycle"
    snapshots = read_json(folder/"complete.json")["snapshots"]
    assert len(snapshots) == 56
    p = np.empty((len(snapshots), snapshots[0]["calib"]["tokens"]))
    for i, snap in enumerate(snapshots):
        np.exp(read_snapshot(folder, "calib", snap), dtype=np.float64, out=p[i])
    singles = [s["calib"]["nll"] for s in snapshots]
    subset = [int(np.argmin(singles))]
    weights = np.ones(1)
    chosen = np.empty_like(p)
    chosen[0] = p[subset[0]]
    mix = chosen[0].copy()
    sample = np.random.default_rng(0).choice(mix.size, 32_768, replace=False)
    sample.sort()
    picks = []
    for k in range(2, max(CAPS)+1):
        direction = (p @ np.reciprocal(mix)) / mix.size
        direction[subset] = -np.inf
        assert direction.max() > 1.
        index = int(direction.argmax())
        subset.append(index)
        chosen[k-1] = p[index]
        weights, mix, loss, gap = joint_fit(chosen[:k], chosen[:k, sample], np.r_[weights, 0.], mix)
        if k in CAPS:
            picks.append(dict(I=CAPS[k], k=k, subset=subset.copy(), weights=weights.tolist(),
                              calibration_nll=loss, solver_gap=gap))
            print("FIT", seed, k, loss, flush=True)
    del p, chosen
    for pick in picks:
        pick.update(score_mixture(snapshots, pick["subset"], pick["weights"],
                                  lambda i: read_snapshot(folder, "val", snapshots[i])))
        print("VALIDATION", seed, pick["I"], pick["validation_nll"], flush=True)
    atomic_json(OUT/f"single_branch_{seed}.json", dict(seed=seed, candidates=len(snapshots), scores=picks))


def gain(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return float(np.mean(np.logaddexp(a, b) - np.log(2.) - .5*(a+b)))


def pairs():
    rows = []
    target = (1, 2, 5, 10, 20, 35, 50)
    asymmetric, _, _, _ = catalog("asymmetric")
    balanced, chain, _, _ = catalog("balanced")
    m1, m1_chain, _, _ = catalog("m1")
    for name, chain_entries, entries in (
        ("c2-m1", m1_chain, m1), ("c2-proxy-balanced", chain, balanced),
    ):
        fit = chain_entries[12]
        result = score_mixture(entries, fit["subset"], fit["weights"], lambda i: raw_snapshot("val", entries[i]))
        rows.append(dict(case=name, k=13, **result))
        print("MATCHED_K", name, result, flush=True)
    branches = [EXPERIMENT/f"shared-s{i}/cycle" for i in (0, 1)]
    forks = [read_json(folder/"complete.json")["snapshots"] for folder in branches]
    for name in ("c2-proxy", "c3-fork"):
        for c in target:
            if name == "c2-proxy":
                a, b = (raw_snapshot("val", asymmetric[i]) for i in (c-1, 113+c-1))
                next_a = raw_snapshot("val", asymmetric[c])
            else:
                a, b = (read_snapshot(folder, "val", snaps[c-1]) for folder, snaps in zip(branches, forks, strict=True))
                next_a = read_snapshot(branches[0], "val", forks[0][c])
            rows.append(dict(case=name, cycle=c, across_branches_gain=gain(a,b), adjacent_same_branch_gain=gain(a,next_a),
                             rms_logp_diff=float(np.sqrt(np.mean(np.square(a-b, dtype=np.float64))))))
            print("PAIR", rows[-1], flush=True)
    atomic_json(OUT/"pairs.json", dict(results=rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=("0", "1", "pairs"))
    part = cli.parse_args().task
    if part == "pairs":
        pairs()
    else:
        single_branch(int(part))
