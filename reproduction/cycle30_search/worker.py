"""Run a single trial and fit the 30-snapshot probability ensemble."""
import argparse
import math
import os
import signal
from pathlib import Path
from time import monotonic

import numpy as np
from design import BASE, OUT, ROOT, factors, key
from cim_common import DATA, E, atomic_json, digest
from cim_fine.cim_select import Fits
from cycle_grid import runtime
from cycle_start_transfer import read_json
from cycle_compare_c3e18 import schedule


def evaluate(folder, snaps, dest):
    assert [s["cycle"] for s in snaps] == list(range(1,31))
    calibration = np.stack([runtime.read_snapshot(folder,"calib",s) for s in snaps])
    fitted = Fits(calibration,[f'cycle-{s["cycle"]}' for s in snaps],dest/"fit")
    assert fitted.backend == "cuda"
    solution = fitted.fit(list(range(30)))
    weights = np.array(solution["weights"])
    assert weights.min() >= 0 and math.isclose(weights.sum(),1.,abs_tol=1e-10)
    del fitted, calibration
    torch = runtime.torch
    mix = torch.zeros(snaps[0]["val"]["tokens"],device="cuda",dtype=torch.float64)
    singles = []
    for s,w in zip(snaps,weights,strict=True):
        vals = runtime.read_snapshot(folder,"val",s)
        single = -float(vals.mean(dtype=np.float64))
        assert math.isclose(single,s["val"]["nll"],abs_tol=1e-9)
        singles.append(single)
        mix.add_(torch.as_tensor(vals,device="cuda",dtype=torch.float64).exp(),alpha=float(w))
    val = float(-mix.log().mean())
    member = float(weights @ np.array(singles))
    assert math.isfinite(val) and solution["gap"] <= 1e-7
    return dict(validation_nll=val, calibration_nll=solution["loss"], weights=weights.tolist(),
                single_validation_nll=singles, weighted_member_nll=member, ensemble_gain=member-val,
                late_minus_early_nll=float(np.mean(singles[-10:])-np.mean(singles[:10])), solver_gap=solution["gap"])


def main(trial):
    dest = OUT/"trials"/trial
    cfg = read_json(dest/"trial.json")
    plan = read_json(OUT/"plan.json")
    assert key(cfg["params"],cfg["seed"]) == trial
    assert cfg["plan_sha256"] == digest(OUT/"plan.json")
    if (dest/"result.json").exists():
        assert read_json(dest/"result.json")["id"] == trial
        return
    runtime.check_sources(plan)
    assert runtime.torch.__version__ == plan["torch"]
    assert all((DATA/f"{split}.bin").stat().st_size == 2*info["tokens"] for split,info in plan["data"].items())
    signal.signal(signal.SIGTERM,runtime.request_stop)
    spec = dict(plan["spec"],seed=cfg["seed"],name=trial)
    spec["cycle_ends"] = [spec["prefix_rows"]+E*n for n in range(1,31)]
    batches,first = schedule(spec)
    assert first == plan["prefix"]["updates"]
    folder = dest/"cycle"
    started = monotonic()
    if cfg.get("archive"):
        folder = Path(cfg["archive"])
        complete = read_json(folder/"complete.json")
        ident = complete["identity"]
        assert ident["data_seed"] == cfg["seed"] and ident["peak"] == round(cfg["params"]["peak"]*100)
        assert ident["prefix_complete_sha256"] == plan["prefix_complete_sha256"]
        assert ident["plan_sha256"] == digest(folder.parents[1]/"plan.json")
        snaps = complete["snapshots"][:30]
    else:
        def rates(group, update, end, peak):
            cycle, offset = divmod(end-spec["prefix_rows"]-1,E)
            return factors(cfg["params"],cycle+1,(offset+1)/E)
        runtime.rates = rates
        identity = dict(trial=trial,plan_sha256=cfg["plan_sha256"],params=cfg["params"],seed=cfg["seed"],
                        prefix_sha256=plan["prefix"]["sha256"],optimizer_at_fork="inherited")
        complete = runtime.train_stage(spec,folder,spec["batch"],identity,batches,first,100,plan["prefix"])
        snaps = complete["snapshots"]
    assert [s["row"] for s in snaps] == spec["cycle_ends"]
    score = evaluate(folder,snaps,dest)
    atomic_json(dest/"result.json",dict(**cfg,**score,elapsed_seconds=monotonic()-started,
                                       slurm_job=os.environ["SLURM_JOB_ID"],snapshots=30))
    print("RESULT",trial,score["validation_nll"],score["calibration_nll"],flush=True)
    if not cfg.get("archive"):
        # Only ephemeral restart slots from this search; prediction packs are retained.
        for file in (dest/"cycle/work").glob("restart_*.pt"):
            with file.open("r+b") as handle:
                handle.truncate(0)
            file.unlink()
        (dest/"cycle/work/restart.json").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trial")
    main(parser.parse_args().trial)
