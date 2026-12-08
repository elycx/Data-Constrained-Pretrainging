"""Greedy calibration selection and held-out scoring for multi-member forks."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reproduction/cim_high"))
from cim_common import DATA, L, atomic_json
from multi_plan import C, INFERENCE, OUT, U, tasks


def group_folder(spec):
    return OUT / f"d{spec['depth']}_w{spec['width']}" / f"m{spec['M']}" / f"p{spec['prefix_percent']:02d}"


def stage_names(spec):
    stages = ["prefix"] if spec["prefix_percent"] > 0 else []
    if spec["prefix_percent"] < 100:
        stages.extend(f"branch{s}" for s in range(spec["M"]))
    return stages


def catalog(spec):
    folder = group_folder(spec)
    data_manifest = json.loads((DATA.parent / "data_manifest.json").read_text())
    # The evaluator reserves the first input token and drops incomplete rows.
    evaluated_tokens = {split: (data_manifest[split]["tokens"] - 1) // L * L
                        for split in ("calib", "val")}
    candidates = []
    sources = [folder / stage / "complete.json" for stage in stage_names(spec)]
    for source in sources:
        complete = json.loads(source.read_text())
        assert complete["spec"] == spec
        assert complete["data_manifest"] == data_manifest
        for snap in complete["snapshots"]:
            item = dict(snap, id=f"{source.parent.name}:row{snap['row']}")
            for split in ("calib", "val"):
                path = Path(item[split]["path"])
                assert item[split]["tokens"] == evaluated_tokens[split], (source, split, item[split]["tokens"])
                assert path.is_file() and path.stat().st_size == evaluated_tokens[split] * 4
            candidates.append(item)
    assert candidates and len({r["id"] for r in candidates}) == len(candidates)
    assert all(len({r[split]["path"] for r in candidates}) == len(candidates)
               for split in ("calib", "val"))
    return candidates


def score_spec(spec):
    from cim_select import Fits, SOLVER, greedy, mixture_audit

    folder = group_folder(spec)
    output = folder / "scores.json"
    if output.exists():
        print("PRESERVE_SCORES", spec["run_id"], flush=True)
        return
    candidates = catalog(spec)
    logp = np.stack([np.memmap(r["calib"]["path"], dtype=np.float32, mode="r") for r in candidates])
    fit_folder = folder / "fits"
    fits = Fits(logp, [r["id"] for r in candidates], fit_folder)
    del logp
    k_cap = min(INFERENCE // spec["decode_flops_per_token"], len(candidates))
    path, trace = greedy(fits, k_cap)
    selected = min(path, key=lambda r: r["loss"])
    active = [(j, w) for j, w in zip(selected["subset"], selected["weights"], strict=True) if w > 0]
    ids, weights = zip(*active)
    calibration = mixture_audit(candidates, ids, weights, "calib")["nll"]
    validation = mixture_audit(candidates, ids, weights, "val")["nll"]
    assert abs(calibration - selected["loss"]) < 1e-8
    actual_decode = len(weights) * spec["decode_flops_per_token"]
    assert actual_decode <= INFERENCE
    selected_rows = [dict(id=candidates[j]["id"], seed=candidates[j]["seed"],
                          stage=candidates[j]["stage"], row=candidates[j]["row"],
                          epoch=candidates[j]["epoch"], weight=w)
                     for j, w in active]
    result = dict(spec=spec, inference_budget=INFERENCE, decode_flops_per_snapshot=spec["decode_flops_per_token"],
                  candidate_pool=len(candidates), k_cap=k_cap, k=len(weights),
                  actual_decode_flops=actual_decode, calibration_nll=calibration,
                  validation_nll=validation, selected=selected_rows,
                  solver=SOLVER, path=path, trace=trace,
                  selection_objective="minimum calibration token NLL by greedy subset growth and simplex weights")
    atomic_json(output, result)
    print("SCORE_COMPLETE", spec["run_id"], f"pool={len(candidates)}", f"k={len(weights)}/{k_cap}",
          f"calib={calibration:.6f}", f"val={validation:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("score", "report"))
    parser.add_argument("--index", type=int, choices=range(len(tasks())))
    args = parser.parse_args()
    if args.mode == "score":
        score_spec(tasks()[args.index])
    else:
        report()


def report():
    import csv

    rows = []
    for spec in tasks():
        result = json.loads((group_folder(spec) / "scores.json").read_text())
        rows.append(dict(N=spec["N"], depth=spec["depth"], width=spec["width"], M=spec["M"],
                         shared_prefix_percent=spec["prefix_percent"],
                         prefix_epochs=spec["prefix_epochs"],
                         recipe_epochs=spec["recipe_epochs"],
                         candidate_pool=result["candidate_pool"], K=result["k"],
                         K_cap=result["k_cap"], calibration_nll=result["calibration_nll"],
                         validation_nll=result["validation_nll"],
                         actual_train_flops=spec["actual_flops"],
                         actual_inference_flops=result["actual_decode_flops"]))
    with (OUT / "comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    grouped = []
    for n, members in sorted({(r["N"], r["M"]) for r in rows}):
        subset = [r for r in rows if r["N"] == n and r["M"] == members]
        best = min(subset, key=lambda r: r["calibration_nll"])
        validation_best = min(subset, key=lambda r: r["validation_nll"])
        grouped.append(dict(N=n, depth=best["depth"], width=best["width"], M=members,
                            best_by_calibration=best,
                            best_by_validation_diagnostic=validation_best))
    atomic_json(OUT / "summary.json", dict(U=U, C=C, I=INFERENCE,
                                           selection="greedy weighted snapshots selected on calibration",
                                           rows=rows, best_prefix_by_N_M=grouped))
    print("REPORT_COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
