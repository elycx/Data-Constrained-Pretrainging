"""Summarize verified endpoint and paired-branch scores using the same 60-epoch budget."""
import csv
import json
from pathlib import Path

from design import OUT


def load(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main():
    trials = OUT / "trials"
    runs = {p.parent.name:load(p) for p in trials.glob("*/trial.json")}
    finished = [load(p) for p in sorted(trials.glob("*/macro_result.json"))]
    primaries = {r["id"]:r for r in finished if r["epochs"] == 60 and r["seed"] == 0}
    baseline = next(r for r in primaries.values() if r["label"] == "one_epoch_linear_reference")
    best = min(primaries.values(), key=lambda r:r["scores"]["equal_cost_60e_30snap"]["calibration_nll"])
    pairs = [load(p) for p in trials.glob("p*/pairs/*/result.json")]
    pairs.sort(key=lambda row:row["calibration_nll"])
    paired = []
    scored = set()
    for row in pairs:
        left, right = (runs[row[key]] for key in ("seed0", "seed1"))
        ids = (left["id"], right["id"])
        if ids in scored:
            continue
        scored.add(ids)
        same = left["params"] == right["params"] and left.get("mode", "one") == right.get("mode", "one") and left.get("pattern") == right.get("pattern")
        if left["id"] in primaries:
            ref = primaries[left["id"]]
        elif not left.get("macro") and left["params"] == baseline["params"]:
            ref = baseline
        else:
            ref = None
        ref_nll = ref["scores"]["equal_cost_60e_30snap"]["validation_nll"] if ref else None
        paired.append(dict(seed0=left["id"], seed1=right["id"], seed0_schedule=left["label"],
                           seed1_schedule=right["label"], same_schedule=same, trained_epochs=60, snapshots=30,
                           calibration_nll=row["calibration_nll"], validation_nll=row["validation_nll"],
                           seed0_weight=row["seed0_weight"], m1_seed0_same_recipe=ref_nll,
                           delta_vs_m1_seed0_same_recipe=row["validation_nll"]-ref_nll if ref else None,
                           m1_calibration_leader=best["label"],
                           delta_vs_m1_leader=row["validation_nll"]-best["scores"]["equal_cost_60e_30snap"]["validation_nll"]))
    write_csv(OUT / "m2_comparison.csv", paired)
    rows = []
    for r in sorted(primaries.values(), key=lambda r:r["scores"]["equal_cost_60e_30snap"]["calibration_nll"]):
        equal = r["scores"]["equal_cost_60e_30snap"]
        first = r["scores"]["first30"]
        pair = next((p for p in paired if p["same_schedule"] and (p["seed0"]==r["id"] or
                     (r==baseline and not runs[p["seed0"]].get("macro") and runs[p["seed0"]]["params"]==r["params"]))),None)
        if pair:
            assert abs(pair["validation_nll"]-equal["validation_nll"]-pair["delta_vs_m1_seed0_same_recipe"])<1e-12
        repeat = next((t for t in finished if t["label"]==r["label"] and t["seed"]==1 and t["epochs"]==60),None)
        snapshots=load(trials/r["id"]/"cycle"/"complete.json")["snapshots"]
        endpoints={s["trained_epochs"]:s["val"]["nll"] for s in snapshots if s["role"]=="end"}
        losses=[endpoints[t] for t in equal["positions"]]
        weighted=sum(w*x for w,x in zip(equal["weights"],losses,strict=True))
        rows.append(dict(schedule=r["label"], seed0_trial=r["id"], first30_epochs=first["trained_epochs"],
                         first30_validation_nll=first["validation_nll"], m1_60e_30snap_calibration=equal["calibration_nll"],
                         m1_60e_30snap_validation=equal["validation_nll"], m2_two_30e_15snap_validation=pair["validation_nll"] if pair else None,
                         m2_delta_vs_m1=pair["delta_vs_m1_seed0_same_recipe"] if pair else None,
                         seed1_60e_30snap_validation=repeat["scores"]["equal_cost_60e_30snap"]["validation_nll"] if repeat else None,
                         weighted_snapshot_validation_nll=weighted, ensemble_gain=weighted-equal["validation_nll"],
                         last10_minus_first10_snapshot_nll=(sum(losses[-10:])-sum(losses[:10]))/10))
    write_csv(OUT / "schedule_comparison.csv", rows)


if __name__ == "__main__":
    main()
