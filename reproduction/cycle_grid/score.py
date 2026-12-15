"""Fully corrective greedy probability ensembles over all budget-eligible snapshots."""
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from cim_common import atomic_json, digest
from cim_fine.cim_select import Fits, SOLVER
from .plan import METHOD


def greedy(fits, allowed, kmax, stopped):
    current = fits.fit([int(np.argmin(fits.singles[:allowed]))])
    path = [current]
    while len(current["subset"]) < kmax:
        if stopped():
            raise SystemExit(75)
        subset = current["subset"]
        weights = torch.as_tensor(current["weights"], device=fits.pg.device, dtype=torch.float64)
        mixture = weights @ fits.pg[subset]
        direction = fits.pg[:allowed] @ mixture.reciprocal() / mixture.numel()
        direction[subset] = -torch.inf
        if float(direction.max()) <= 1. + SOLVER["gap_tol"]:
            break
        candidate = int(direction.argmax())
        added = fits.fit(subset + [candidate])
        if added["loss"] > current["loss"] + 1e-7:
            raise RuntimeError("Adding a snapshot increased the corrected calibration objective")
        current = added
        path.append(current)
    return path


def validate_mixtures(folder, choices, snapshots, read_snapshot, stopped, device="cuda"):
    tokens = snapshots[0]["val"]["tokens"]
    uses = defaultdict(list)
    for i, (_, subset, weights) in enumerate(choices):
        for s,w in zip(subset,weights,strict=True):
            uses[s].append((i,w))
    mixtures = torch.zeros((len(choices),tokens),dtype=torch.float64,device=device)
    for index,members in uses.items():
        if stopped():
            raise SystemExit(75)
        values = read_snapshot(folder,"val",snapshots[index])
        p = torch.as_tensor(values,device=device,dtype=torch.float64).exp()
        for i,w in members:
            mixtures[i].add_(p,alpha=w)
    result = -mixtures.log().mean(dim=1).cpu().numpy()
    assert np.isfinite(result).all()
    for (_,subset,_), nll in zip(choices,result,strict=True):
        if len(subset)==1:
            assert abs(nll-snapshots[subset[0]]["val"]["nll"]) < 1e-9
    return result


def score(group, peak, folder, done, plan, read_snapshot, stopped):
    snapshots = done["snapshots"]
    calibration = np.empty((len(snapshots),snapshots[0]["calib"]["tokens"]),dtype=np.float32)
    for i,snap in enumerate(snapshots):
        if stopped():
            raise SystemExit(75)
        calibration[i] = read_snapshot(folder,"calib",snap)
        assert abs(-calibration[i].mean(dtype=np.float64)-snap["calib"]["nll"]) < 1e-9
    fits = Fits(calibration,[f'cycle-{s["cycle"]}' for s in snapshots],folder/"work"/"fits")
    del calibration
    assert fits.backend == "cuda"
    choices = []
    for budget in group["budgets"]:
        count = budget["cycles"]
        assert count == sum(s["row"] <= budget["rows"] for s in snapshots)
        caps = [min(count, i//group["decode_flops"]) for i in plan["inference_budgets"]]
        path = greedy(fits,count,max(caps),stopped)
        for inference,cap in zip(plan["inference_budgets"],caps,strict=True):
            best = min(path[:cap],key=lambda entry:entry["loss"])
            subset, weights = zip(*[(s,w) for s,w in zip(best["subset"],best["weights"],strict=True) if w>0],strict=True)
            assert 0<len(subset)<=cap and math.isclose(sum(weights),1.,abs_tol=1e-10)
            row = dict(group=group["name"],depth=group["depth"],N=group["N"],C_prime=group["prefix_flops"],
                prefix_epochs=group["prefix_epochs"],peak=peak/100,C=budget["budget"],actual_train_flops=budget["train_flops"],
                I=inference,actual_inference_flops=len(subset)*group["decode_flops"],k=len(subset),candidates=count,
                calibration_nll=best["loss"], members=[dict(cycle=snapshots[s]["cycle"], epoch=snapshots[s]["epoch"],weight=w)
                                                          for s,w in zip(subset,weights,strict=True)])
            choices.append((row,subset,weights))
        print("CALIBRATION",group["name"],peak,budget["budget"],count,len(path),flush=True)
    del fits
    torch.cuda.empty_cache()
    validation = validate_mixtures(folder,choices,snapshots,read_snapshot,stopped)
    rows = [dict(row,validation_nll=float(value)) for (row,_,_),value in zip(choices,validation,strict=True)]
    atomic_json(folder/"scores.json",dict(method=METHOD,solver=SOLVER,scorer_sha256=digest(Path(__file__)),
        train_sha256=digest(folder/"complete.json"),scores=rows))
