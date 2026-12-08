"""Compare transfer by total epochs and by twice the epochs before cycling."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

from cim_common import DATA, E, L, MODELS, PLAN, ROOT, U, atomic_json, digest, schedule, targets_at

OUT = ROOT / "reproduction/outputs/u20_c5e17_cycle_start_transfer"
BASELINE = ROOT / "reproduction/outputs/u20_c5e17_cycle_peak/original"
BUDGET = 500_000_000_000_000_000
DEPTH = 8
SEED = 0
MODEL = next(model for model in MODELS if int(model["depth"]) == DEPTH)
N = int(MODEL["N_paper"])
ROW_FLOPS = L * int(MODEL["train_flops_per_padded_token"])
DECODE_FLOPS = int(MODEL["decode_budget_flops_per_token"])
ROWS = BUDGET // ROW_FLOPS
R = targets_at(ROWS) / U
BUDGETS = (300_000_000, 600_000_000, 1_200_000_000, 2_400_000_000, 4_800_000_000)
ARMS = ("p30_total", "p30_prefix", "p70_total", "p70_prefix")
REFERENCE = "p50_original"


def recipe(arm):
    p = 50 if arm == REFERENCE else int(arm[1:3])
    start = ROWS * p // 100
    ends = list(range(start + E, ROWS, E)) + [ROWS]
    batches = [
        (a, min(a + 240, stop))
        for begin, stop in zip([0, start, *ends[:-1]], [start, *ends], strict=True)
        for a in range(begin, stop, 240)
    ]
    warmup = max(1, min(200, len(schedule(ROWS)[2]) // 10))
    prefix_epochs = targets_at(start) / U
    transfer_epochs = 2 * prefix_epochs if arm.endswith("_prefix") else R
    elr = 3.953e4 * U**-1.0141 * N**.2735 * transfer_epochs**.1199
    wd = 107.5 * U**-.8702 * N**.3978 * transfer_epochs**.6600
    return dict(arm=arm, p=p / 100, U=U, M=1, depth=DEPTH, N=N, seed=SEED,
                nominal_flops=BUDGET, actual_train_flops=ROWS * ROW_FLOPS,
                rows=ROWS, training_target_tokens=targets_at(ROWS), R=R,
                cycle_start_row=start, prefix_epochs=prefix_epochs,
                transfer_epochs=transfer_epochs, elr=elr, wd=wd, lr_multiplier=elr / wd,
                cycle_ends=ends, updates=len(batches), warmup_updates=warmup), batches


def read_json(path):
    return json.loads(path.read_text())


def freeze_plan():
    ref, batches = recipe(REFERENCE)
    assert (ref["cycle_start_row"], ref["cycle_ends"], batches) == schedule(ROWS)
    historical = read_json(BASELINE / "complete.json")
    historical_recipe = historical["identity"]["common"]["recipe"]
    assert (historical_recipe["R"], historical_recipe["warmup_updates"]) == (R, ref["warmup_updates"])
    assert historical_recipe["N"] == N and historical_recipe["seed"] == SEED
    assert historical_recipe["training_flops"] == ref["actual_train_flops"]
    assert [s["row"] for s in historical["snapshots"]] == ref["cycle_ends"]
    for path in (ROOT / "upstream/train.py", ROOT / "reproduction/cim_train.py",
                 ROOT / "reproduction/cim_common.py", PLAN / "models.csv"):
        assert digest(path) == historical["identity"]["common"]["sha256"][str(path.relative_to(ROOT))]
    data = read_json(DATA.parent / "data_manifest.json")
    assert data == historical["identity"]["common"]["data"]
    for split, info in data.items():
        path = DATA / f"{split}.bin"
        assert path.stat().st_size == info["tokens"] * 2 and digest(path) == info["sha256"], path
    for arm in ARMS:
        spec, batches = recipe(arm)
        assert batches[0][0] == 0 and batches[-1][1] == ROWS
        assert all(a1 == b0 for (_, a1), (b0, _) in zip(batches, batches[1:]))
        assert all(0 < b - a <= 240 for a, b in batches)
        assert spec["warmup_updates"] < next(i for i, (_, b) in enumerate(batches, 1)
                                               if b == spec["cycle_start_row"])
        lengths = [b - a for a, b in zip([spec["cycle_start_row"], *spec["cycle_ends"][:-1]],
                                         spec["cycle_ends"], strict=True)]
        assert all(length == E for length in lengths[:-1]) and 0 < lengths[-1] <= E
    plan = dict(arms=[recipe(arm)[0] for arm in ARMS], reference=ref, data=data,
                decode_flops=DECODE_FLOPS, inference_budgets=BUDGETS,
                reference_training_sha256=digest(BASELINE / "complete.json"),
                reference_fit_sha256=digest(BASELINE / "weighted_greedy.json"),
                matched_pool="Most recent 22 cycle snapshots per arm",
                warmup="200 updates, frozen to the historical P=50% recipe",
                validation="Report NLL after calibration-only selection")
    atomic_json(OUT / "plan.json", plan)
    for spec in plan["arms"]:
        print({key: spec[key] for key in ("arm", "R", "prefix_epochs", "transfer_epochs", "wd",
                                          "lr_multiplier", "updates")},
              "snapshots", len(spec["cycle_ends"]))


def train(arm):
    import random
    import signal
    import time

    import numpy as np
    import torch
    import cim_train

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    spec, batches = recipe(arm)
    plan = read_json(OUT / "plan.json")
    assert spec in plan["arms"]
    folder = OUT / arm
    folder.mkdir(parents=True, exist_ok=True)
    files = (Path(__file__), Path(cim_train.__file__), ROOT / "upstream/train.py",
             ROOT / "reproduction/cim_common.py", PLAN / "models.csv")
    identity = dict(recipe=spec, data=plan["data"], attention="SDPA", torch=torch.__version__,
                    sha256={str(p.resolve().relative_to(ROOT)): digest(p) for p in files})
    complete = folder / "complete.json"
    if complete.exists():
        assert read_json(complete)["identity"] == identity
        print("PRESERVE_COMPLETE", arm, flush=True)
        return

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    ns = cim_train.upstream(DEPTH, R)
    config = ns["GPTConfig"](n_layer=DEPTH, n_head=DEPTH, n_embd=64 * DEPTH)
    with torch.device("meta"):
        model = ns["GPT"](config)
    model.to_empty(device="cuda")
    model.init_weights()
    optimizer = model.setup_optimizer(spec["lr_multiplier"], spec["wd"])
    loader = cim_train.Rows(SEED)
    microbatch = ns["device_batch_size"]

    checkpoint = folder / "resume.pt"
    completed, snapshots, history, elapsed = 0, [], [], 0.
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert state["identity"] == identity
        completed, snapshots, history, elapsed = (state[key] for key in
                                                   ("completed", "snapshots", "history", "elapsed"))
        assert len(history) == completed
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["np_rng"])
        random.setstate(state["python_rng"])
        del state
        print("RESTORED", arm, completed, flush=True)
    compiled = torch.compile(model, dynamic=True)
    started = last_save = time.monotonic()
    stop_requested = False

    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)

    def save():
        cim_train.atomic_torch(checkpoint, dict(
            identity=identity, completed=completed, snapshots=snapshots, history=history,
            elapsed=elapsed + time.monotonic() - started, model=model.state_dict(),
            optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(), np_rng=np.random.get_state(),
            python_rng=random.getstate()))
        atomic_json(folder / "progress.json", dict(completed=completed, total=len(batches),
                    snapshots=len(snapshots), elapsed=elapsed + time.monotonic() - started))

    ends = spec["cycle_ends"]
    start = spec["cycle_start_row"]
    warmup = spec["warmup_updates"]
    assert [s["row"] for s in snapshots] == [end for end in ends if completed and end <= batches[completed - 1][1]]
    print(json.dumps(dict(recipe=spec, microbatch=microbatch, torch=torch.__version__,
                          gpu=torch.cuda.get_device_name(), job=os.environ.get("SLURM_JOB_ID"))), flush=True)
    for i in range(completed, len(batches)):
        a, b = batches[i]
        if i < warmup:
            lr = wd = (i + 1) / warmup
        elif b <= start:
            lr = wd = 1.
        else:
            cycle_index = len(snapshots)
            cycle_start = ends[cycle_index - 1] if cycle_index else start
            fraction = (b - cycle_start) / (ends[cycle_index] - cycle_start)
            lr, wd = 1. - .92 * fraction, .7 + .3 * fraction
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr
            group["weight_decay"] = group["initial_wd"] * wd
        ids = loader.ids(a, b - a)
        tokens = sum(min(L, U - row * L) for row in ids)
        assert tokens == targets_at(b) - targets_at(a)
        nll = 0.
        for offset in range(0, len(ids), microbatch):
            x, y = loader.get(ids[offset:offset + microbatch])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = compiled(x, y, reduction="none").sum() / tokens
            loss.backward()
            nll += float(loss.detach())
        if not math.isfinite(nll):
            raise RuntimeError(f"Nonfinite NLL at update {i + 1}")
        optimizer.step()
        model.zero_grad(set_to_none=True)
        completed = i + 1
        epoch = targets_at(b) / U
        history.append((completed, epoch, tokens, lr, wd, nll))
        if completed % 40 == 0 or b in ends:
            print(f"PROGRESS {arm} {completed}/{len(batches)} epoch={epoch:.6f} train_nll={nll:.6f}",
                  flush=True)
        if b in ends:
            tag = f"snapshot_{len(snapshots):03d}"
            snap = dict(index=len(snapshots), update=completed, row=b, epoch=epoch)
            for split in ("calib", "val"):
                path = folder / f"{tag}_{split}_logp.f32"
                meta = cim_train.evaluate(compiled, split, microbatch, path)
                meta["nll"] = float(-np.memmap(path, dtype=np.float32, mode="r").mean(dtype=np.float64))
                assert math.isfinite(meta["nll"])
                snap[split] = meta
            snapshots.append(snap)
            print(f"VALIDATION {arm} snapshot={tag} epoch={epoch:.6f} nll={snap['val']['nll']:.8f}", flush=True)
            save()
            last_save = time.monotonic()
        if time.monotonic() - last_save >= 300:
            save()
            last_save = time.monotonic()
        if stop_requested and completed < len(batches):
            save()
            raise SystemExit(75)

    assert sum(row[2] for row in history) == targets_at(ROWS)
    assert [snap["row"] for snap in snapshots] == ends
    write_csv(folder / "training_steps.csv",
              [dict(zip(("update", "epoch", "target_tokens", "lr_multiplier", "wd_multiplier",
                         "training_nll"), row, strict=True)) for row in history])
    atomic_json(complete, dict(identity=identity, updates=completed, snapshots=snapshots,
                               elapsed_seconds=elapsed + time.monotonic() - started))
    print("COMPLETE_TRAIN", arm, completed, len(snapshots), flush=True)


def write_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("plan", "train"))
    parser.add_argument("arm", choices=ARMS, nargs="?")
    args = parser.parse_args()
    if args.command == "plan":
        freeze_plan()
    else:
        train(args.arm)
