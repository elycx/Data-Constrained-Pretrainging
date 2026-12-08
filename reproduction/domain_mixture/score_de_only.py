"""Reselect ensembles using calibration NLL from one chosen domain only."""
import csv
import os
import sys

import numpy as np

from common import CAL, I_GRID, OUTPUT, POOL, ROOT, RUN_STORE, TARGET_DOMAIN, VAL, WORK, grid, read, save
from score import measure


CALIB_DOMAIN = os.environ.get("SINGLE_CALIB_DOMAIN", "german")
assert CALIB_DOMAIN in ("general", "german")
DEST = OUTPUT / f"selection_{CALIB_DOMAIN}_only"


def score(index):
    assert TARGET_DOMAIN == "german"
    sys.path.insert(0, str(ROOT / "reproduction/cim_high"))
    from cim_select import Fits, greedy

    g = grid()[index]
    pool, manifests = [], []
    folder = WORK / f"scores_{CALIB_DOMAIN}_only" / g["id"]
    dst = DEST / "groups" / f"{g['id']}.json"
    if dst.exists():
        print("Preserve existing German-only selection", g["id"], flush=True)
        return
    for seed in range(g["M"]):
        d = read(RUN_STORE / g["id"] / f"seed{seed}" / "complete.json")
        assert d["identity"]["group"] == g
        assert d["german_tokens"] == d["general_tokens"] == g["tokens_per_source_per_seed"]
        assert len(d["snapshots"]) == POOL // g["M"]
        pool.extend(dict(s, id=f"seed{seed}:step{s['step']}") for s in d["snapshots"])
        manifests.append(d["identity"])
    assert len(pool) == POOL and len({s["id"] for s in pool}) == POOL

    caps = {i: min(i // g["decode_flops_per_token"], POOL) for i in I_GRID}
    cache = np.stack([np.memmap(s[f"{CALIB_DOMAIN}_calib"], dtype=np.float16, mode="r") for s in pool])
    assert cache.shape == (POOL, CAL)
    fits = Fits(cache, [s["id"] for s in pool], folder / "fits")
    del cache
    path, trace = greedy(fits, max(caps.values()))
    benchmark = read(WORK / "benchmark_inputs.json")
    measured, rows = {}, []
    for budget, cap in caps.items():
        base = dict(group=g["id"], N=g["N"], M=g["M"], I=budget, k_cap=cap, feasible=cap > 0,
                    training_flops=g["training_flops"], decode_flops_per_snapshot=g["decode_flops_per_token"],
                    candidate_pool=POOL, german_repeat_per_trajectory=g["repeat"])
        if not cap:
            rows.append(base)
            continue
        choice = path[cap - 1]
        active = [(i, w) for i, w in zip(choice["subset"], choice["weights"], strict=True) if w > 0]
        key = tuple(active)
        indices, weights = zip(*active)
        selected = [pool[i] for i in indices]
        if key not in measured:
            measured[key] = measure(g, selected, weights, benchmark)
        metrics = measured[key]
        assert abs(metrics[f"{CALIB_DOMAIN}_calib_nll"] - choice["loss"]) < 1e-8
        rows.append(dict(**base, **metrics, k=len(weights), actual_decode_flops=len(weights)*g["decode_flops_per_token"],
                         selection_calib_nll=choice["loss"],
                         selected=[dict(id=s["id"], seed=s["seed"], step=s["step"], repeat=s["repeat"], weight=w)
                                   for s, w in zip(selected, weights, strict=True)]))
    save(dst, dict(group=g, rows=rows, path=path, trace=trace, solver=__import__("cim_select").SOLVER,
                   calibration=f"{CALIB_DOMAIN}-only mean token NLL", manifests=manifests))
    print("GERMAN_ONLY_SCORE_COMPLETE", g["id"],
          [(r["I"], r.get("general_val_nll"), r.get("german_val_nll")) for r in rows], flush=True)


def report():
    rows = []
    baseline = {g["id"]: read(OUTPUT / "groups" / f"{g['id']}.json")["rows"] for g in grid()}
    for g in grid():
        data = read(DEST / "groups" / f"{g['id']}.json")
        for new, old in zip(data["rows"], baseline[g["id"]], strict=True):
            row = dict(new)
            row.pop("selected", None)
            row["selection"] = f"{CALIB_DOMAIN}_only"
            if new["feasible"]:
                old_selected = old["selected"]
                row["baseline_k"] = old["k"]
                row["baseline_selection_calib_nll"] = old["balanced_calib_nll"]
                row["baseline_general_val_nll"] = old["general_val_nll"]
                row["baseline_german_val_nll"] = old["german_val_nll"]
                row["delta_general_val_nll"] = new["general_val_nll"] - old["general_val_nll"]
                row["delta_german_val_nll"] = new["german_val_nll"] - old["german_val_nll"]
                row["baseline_selected"] = old_selected
            rows.append(row)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (DEST / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    winners = []
    for budget in I_GRID:
        feasible = [r for r in rows if r["I"] == budget and r["feasible"]]
        winner = min(feasible, key=lambda r: r[f"{CALIB_DOMAIN}_calib_nll"])
        winners.append(winner)
    with (DEST / "selected_by_I.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(winners)
    print("GERMAN_ONLY_REPORT_COMPLETE", len(rows), flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("score", "report"))
    parser.add_argument("--index", type=int, choices=range(len(grid())))
    args = parser.parse_args()
    score(args.index) if args.mode == "score" else report()


if __name__ == "__main__":
    main()
