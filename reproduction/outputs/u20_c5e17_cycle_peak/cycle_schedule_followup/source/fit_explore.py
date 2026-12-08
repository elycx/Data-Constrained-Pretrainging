"""Audit the realized training schedule, then fit and score all snapshot budgets."""
import argparse
import math

import fit as fitting
import report as audit
from cim_common import atomic_json, digest
from recipe import BATCHES, ENDS, HALF, PREFIX_STEPS, RECIPE, ROWS
from variants import OUT, PHASES, SPECS, SWEEP, rates


def score(phase):
    peaks = {name: spec.get("peak", 1.) for name, spec in SPECS.items()}
    fitting.OUT, fitting.PEAKS = OUT, peaks
    audit.OUT, audit.PEAKS = OUT, peaks
    folder = OUT / phase
    complete = folder / "complete.json"
    training = audit.load_json(complete)
    prefix = audit.load_json(SWEEP / "prefix/complete.json")
    identity = training["identity"]
    assert identity["common"] == prefix["identity"]["common"]
    assert identity["common"]["recipe"] == RECIPE and identity["schedule"] == SPECS[phase]
    assert training["step"] == RECIPE["updates"] and training["rows"] == ROWS
    assert [s["row"] for s in training["snapshots"]] == ENDS

    ordinal = 0
    start = HALF
    steps = audit.read_steps(folder, PREFIX_STEPS+1, RECIPE["updates"])
    for i, row in enumerate(steps, PREFIX_STEPS):
        end = BATCHES[i][1]
        stop = ENDS[ordinal]
        lr, wd = rates(phase, i, end, start, stop, ordinal)
        assert math.isclose(float(row["lr_multiplier"]), lr, abs_tol=1e-13, rel_tol=0.)
        assert math.isclose(float(row["wd_multiplier"]), wd, abs_tol=1e-13, rel_tol=0.)
        if end == stop:
            ordinal += 1
            start = stop
    assert ordinal == len(ENDS)
    print(f"AUDITED_SCHEDULE {phase} updates={len(steps)}", flush=True)

    destination = folder / "ensemble_scores.json"
    receipt = dict(training_sha256=digest(complete), phase=phase, candidates=len(ENDS))
    if destination.exists():
        assert audit.load_json(destination)["manifest"] == receipt
        print("PRESERVE_SCORES", phase, flush=True)
        return
    fitting.fit(phase, workers=4)
    ensemble = audit.audit_fits(phase, training)
    atomic_json(destination, dict(manifest=receipt, scores=ensemble))
    print(f"COMPLETE_SCORES {phase} k37={ensemble[-1]['validation_nll']:.8f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int, choices=range(len(PHASES)))
    args = parser.parse_args()
    score(PHASES[args.index])
