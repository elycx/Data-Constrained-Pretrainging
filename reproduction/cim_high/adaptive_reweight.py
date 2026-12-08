"""Run one matched U20M recipe with late, checkpoint-based difficulty weighting."""
import argparse
import csv
import fcntl
import json
import math
from pathlib import Path
import random
import signal
import time

import numpy as np

from cim_common import BASE, DATA, E, L, ROOT, U, atomic_json, digest, schedule, targets_at

RUN_ID = "d9_B800000000000000000_s0"
REFERENCE = BASE / "runs" / RUN_ID
OUTPUT = BASE / "adaptive_reweight_d9_seed0"
K_VALUES = (1, 2, 4, 8, 16)
WEIGHT_START = 0.75
LOW, HIGH = 0.8, 1.2


def recipe():
    control = json.loads((REFERENCE / "complete.json").read_text())
    half, ends, batches = schedule(control["rows"])
    assert control["updates"] == len(batches)
    assert ends == [snap["row"] for snap in control["snapshots"]]
    start, end = WEIGHT_START * control["training_target_tokens"], control["training_target_tokens"]
    boundaries = np.array([targets_at(a) for a, _ in batches])
    refresh = [
        int(np.argmin(np.abs(boundaries - target)))
        for target in np.arange(start, end, U)
    ]
    assert refresh == sorted(set(refresh))
    return control, half, ends, batches, refresh


def assign_weights(scores):
    if scores.shape != (E,) or not np.isfinite(scores).all():
        raise ValueError("Training-sequence scores must be finite and cover every row")
    order = np.argsort(-scores, kind="stable")
    weights = np.full(E, LOW, dtype=np.float32)
    weights[order[:E // 2]] = HIGH
    return weights


def rank_training(model, compiled, loader, batch):
    import torch

    scores = np.empty(E, dtype=np.float32)
    counts = np.minimum(L, U - np.arange(E) * L)
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, E, batch):
                stop = min(start + batch, E)
                x, y = loader.get(range(start, stop))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses = compiled(x, y, reduction="none").view_as(y)
                scores[start:stop] = losses.sum(dim=1).float().cpu().numpy() / counts[start:stop]
    finally:
        model.train()
    weights = assign_weights(scores)
    return weights, dict(mean_nll=float(scores.mean()),
                         hard_nll=float(scores[weights == HIGH].mean()),
                         easy_nll=float(scores[weights == LOW].mean()))


def train():
    import torch
    from cim_train import Rows, atomic_torch, evaluate, upstream

    control, half, ends, batches, refresh = recipe()
    row = control["identity"]["run"]
    d, r, seed, n = int(row["depth"]), float(row["R"]), int(row["seed"]), int(row["N"])
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    for name, metadata in control["identity"]["data_manifest"].items():
        path = DATA / f"{name}.bin"
        assert path.stat().st_size == metadata["tokens"] * 2 and digest(path) == metadata["sha256"]
    for path, sha in control["identity"]["code_sha256"].items():
        assert digest(ROOT / path) == sha, path

    identity = dict(reference=str(REFERENCE), original=control["identity"],
                    code_sha256=digest(Path(__file__)), weights=[LOW, HIGH],
                    unit="mean target NLL per training sequence",
                    denominator="unweighted valid target count per update",
                    refresh_updates=refresh,
                    refresh_epochs=[targets_at(batches[i][0]) / U for i in refresh])
    manifest = OUTPUT / "identity.json"
    if manifest.exists():
        assert json.loads(manifest.read_text()) == identity
    else:
        atomic_json(manifest, identity)
    if (OUTPUT / "complete.json").exists():
        return

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    ns = upstream(d, r)
    with torch.device("meta"):
        model = ns["GPT"](ns["GPTConfig"](n_layer=d, n_head=d, n_embd=64*d))
    model.to_empty(device="cuda")
    model.init_weights()
    elr = 3.953e4 * U**-1.0141 * n**.2735 * r**.1199
    wd = 107.5 * U**-.8702 * n**.3978 * r**.6600
    optimizer = model.setup_optimizer(elr/wd, wd)
    warmup = max(1, min(200, len(batches)//10))
    batch, loader = ns["device_batch_size"], Rows(seed)
    compiled = torch.compile(model, dynamic=True)

    restart = OUTPUT / "restart.pt"
    completed, elapsed = 0, 0.
    snapshots, rankings = [], []
    weights = None
    if restart.exists():
        state = torch.load(restart, map_location="cpu", weights_only=False)
        assert state["identity"] == identity
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["numpy_rng"])
        random.setstate(state["python_rng"])
        completed, elapsed = state["completed"], state["elapsed"]
        snapshots, rankings, weights = state["snapshots"], state["rankings"], state["weights"]
        del state
    start = last_save = time.monotonic()
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    def checkpoint():
        atomic_torch(restart, dict(identity=identity, model=model.state_dict(),
                                  optimizer=optimizer.state_dict(), completed=completed,
                                  snapshots=snapshots, rankings=rankings, weights=weights,
                                  rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                                  numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                                  elapsed=elapsed + time.monotonic() - start))

    signal.signal(signal.SIGTERM, request_stop)
    print("TRAIN", RUN_ID, identity["refresh_epochs"], "resume_update", completed, flush=True)
    for i, (a, b) in enumerate(batches[completed:], completed):
        if i in refresh:
            rank_start = time.monotonic()
            weights, stats = rank_training(model, compiled, loader, batch)
            record = dict(update=i, epoch=targets_at(a)/U,
                          seconds=time.monotonic()-rank_start, **stats)
            rankings.append(record)
            print("REWEIGHT", json.dumps(record), flush=True)
        if i < warmup:
            lr_factor = wd_factor = (i+1)/warmup
        elif b <= half:
            lr_factor = wd_factor = 1.
        else:
            cycle_end = next(end for end in ends if b <= end)
            cycle_index = ends.index(cycle_end)
            cycle_start = ends[cycle_index-1] if cycle_index else half
            fraction = (b-cycle_start)/(cycle_end-cycle_start)
            lr_factor, wd_factor = 1-.92*fraction, .7+.3*fraction
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr_factor
            group["weight_decay"] = group["initial_wd"] * wd_factor

        ids = loader.ids(a, b-a)
        valid = sum(min(L, U-j*L) for j in ids)
        batch_weights = torch.as_tensor(weights[ids], device="cuda") if weights is not None else None
        loss_sum = 0.
        for offset in range(0, len(ids), batch):
            x, y = loader.get(ids[offset:offset+batch])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = compiled(x, y, reduction="none")
                if batch_weights is not None:
                    losses = losses.view_as(y) * batch_weights[offset:offset+len(x), None]
                loss = losses.sum()/valid
            loss.backward()
            loss_sum += float(loss.detach())
        if not math.isfinite(loss_sum):
            raise RuntimeError(f"Nonfinite loss at update {i+1}")
        optimizer.step()
        model.zero_grad(set_to_none=True)
        completed = i+1
        if b in ends:
            snap = dict(index=len(snapshots), row=b, epoch=targets_at(b)/U, update=completed)
            for split in ("calib", "val"):
                snap[split] = evaluate(compiled, split, batch, OUTPUT / f"row{b}_{split}_logp.f32")
            snapshots.append(snap)
        if completed % 100 == 0 or b in ends:
            print(f"PROGRESS {completed}/{len(batches)} epoch={targets_at(b)/U:.6f} loss={loss_sum:.6f}", flush=True)
        now = time.monotonic()
        if b in ends or stop or now-last_save >= 180:
            checkpoint()
            last_save = now
        if stop:
            raise SystemExit(75)
    atomic_torch(OUTPUT / "final_model.pt", model.state_dict())
    atomic_json(OUTPUT / "complete.json", dict(identity=identity, snapshots=snapshots, rankings=rankings,
                                             elapsed_seconds=elapsed + time.monotonic() - start))
    restart.unlink(missing_ok=True)
    print("TRAIN_COMPLETE", flush=True)


def score():
    from cim_select import Fits, SOLVER, greedy, mixture_audit

    historical = ROOT / "reproduction/outputs/u20_shared_prefix_c8e17/p100/selection.json"
    original = json.loads(historical.read_text())
    trained = json.loads((OUTPUT / "complete.json").read_text())
    old = original["candidates"]
    new = [dict(snap, id=f"adaptive:row{snap['row']}") for snap in trained["snapshots"]]
    keys = ("row", "epoch", "update")
    assert [tuple(s[k] for k in keys) for s in old] == [tuple(s[k] for k in keys) for s in new]
    assert all(old_fit["solver"] == SOLVER for old_fit in original["path"][:max(K_VALUES)])
    logp = np.stack([np.memmap(s["calib"]["path"], mode="r", dtype=np.float32) for s in new])
    fits = Fits(logp, [s["id"] for s in new], OUTPUT / "fits")
    del logp
    new_path, trace = greedy(fits, max(K_VALUES))
    atomic_json(OUTPUT / "selection.json", dict(path=new_path, trace=trace, candidates=new))

    def metrics(pool, fit):
        subset, weights = fit["subset"], fit["weights"]
        assert [pool[j]["id"] for j in subset] == fit["ids"]
        calib = mixture_audit(pool, subset, weights, "calib")["nll"]
        assert abs(calib-fit["loss"]) < 1e-8
        val = mixture_audit(pool, subset, weights)["nll"]
        return dict(k_active=sum(w > 0 for w in weights), calib_nll=calib, val_nll=val)

    results = []
    for k in K_VALUES:
        base, adaptive = metrics(old, original["path"][k-1]), metrics(new, new_path[k-1])
        results.append(dict(k=k, **{f"original_{key}": value for key, value in base.items()},
                            **{f"adaptive_{key}": value for key, value in adaptive.items()},
                            delta_val_nll=adaptive["val_nll"]-base["val_nll"]))
    final = [mixture_audit(pool, [len(pool)-1], [1.])["nll"] for pool in (old, new)]
    prefix = [i for i, snap in enumerate(old) if snap["update"] <= trained["rankings"][0]["update"]]
    prefix_matches = {split: sum(old[i][split]["sha256"] == new[i][split]["sha256"] for i in prefix)
                      for split in ("calib", "val")}
    with (OUTPUT / "comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    atomic_json(OUTPUT / "comparison.json", dict(results=results, original_final_val_nll=final[0],
                adaptive_final_val_nll=final[1], prefix_snapshot_count=len(prefix),
                prefix_bitwise_matches=prefix_matches, original_selection=str(historical)))
    print("COMPARISON_COMPLETE", json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "train", "score"))
    args = parser.parse_args()
    if args.command == "check":
        control, _, _, batches, refresh = recipe()
        assert REFERENCE.name == control["identity"]["run"]["run_id"]
        weights = assign_weights(np.arange(E))
        assert np.all(weights[:E//2] == LOW) and np.all(weights[E//2:] == HIGH)
        print("Matched recipe", control["R"], "refresh epochs",
              [targets_at(batches[i][0])/U for i in refresh])
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / f"{args.command}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (train if args.command == "train" else score)()


if __name__ == "__main__":
    main()
