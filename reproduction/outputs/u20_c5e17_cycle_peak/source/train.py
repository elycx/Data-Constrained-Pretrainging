"""Train a shared prefix and three paired cycle schedules on separate Slurm tasks."""
import argparse
import csv
import json
import math
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch

import cim_train
from cim_common import DATA, PLAN, ROOT, U, atomic_json, digest, targets_at
from recipe import (BATCHES, DEPTH, ENDS, HALF, N, OUT, PEAKS, PREFIX_EVAL_ROWS,
                    PREFIX_STEPS, R, RECIPE, ROWS, SEED, learning_rates)

DATA_MANIFEST = json.loads((DATA.parent / "data_manifest.json").read_text())
SHARED = OUT / "prefix"
PHASES = ("prefix", *PEAKS)


def identity():
    paths = (Path(__file__), Path(__file__).with_name("recipe.py"), Path(cim_train.__file__),
             ROOT / "upstream/train.py", ROOT / "reproduction/cim_common.py", PLAN / "models.csv")
    return dict(recipe=RECIPE, data=DATA_MANIFEST,
                sha256={str(p.relative_to(ROOT)): digest(p) for p in paths},
                attention="SDPA", torch=torch.__version__)


def checked_data():
    for split, info in DATA_MANIFEST.items():
        path = DATA / f"{split}.bin"
        assert path.stat().st_size == 2 * info["tokens"] and digest(path) == info["sha256"], path


def write_training_csv(folder, history):
    path = folder / "training_steps.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("update", "epoch", "target_tokens", "lr_multiplier", "wd_multiplier", "training_nll"))
        writer.writerows(history)
    temp.replace(path)


def run(phase, soft_seconds):
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    folder = OUT / phase
    folder.mkdir(parents=True, exist_ok=True)
    common = identity()
    is_prefix = phase == "prefix"
    peak = 1. if is_prefix else PEAKS[phase]
    spec = dict(common=common, phase=phase, cycle_peak=peak)
    complete = folder / "complete.json"
    if complete.exists():
        assert json.loads(complete.read_text())["identity"] == spec
        print("PRESERVE_COMPLETE", phase, flush=True)
        return
    checked_data()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    ns = cim_train.upstream(DEPTH, R)
    config = ns["GPTConfig"](n_layer=DEPTH, n_head=DEPTH, n_embd=64 * DEPTH)
    with torch.device("meta"):
        model = ns["GPT"](config)
    model.to_empty(device="cuda")
    model.init_weights()
    elr = 3.953e4 * U**-1.0141 * N**.2735 * R**.1199
    wd = 107.5 * U**-.8702 * N**.3978 * R**.6600
    optimizer = model.setup_optimizer(elr / wd, wd)
    loader = cim_train.Rows(SEED)
    batch_size = ns["device_batch_size"]

    checkpoint_path = folder / "resume.pt"
    first_update = 0 if is_prefix else PREFIX_STEPS
    last_update = PREFIX_STEPS if is_prefix else len(BATCHES)
    end_rows = HALF if is_prefix else ROWS
    eval_rows = set(PREFIX_EVAL_ROWS if is_prefix else ENDS)
    step, history, snapshots, elapsed = first_update, [], [], 0.
    start_path = checkpoint_path
    if not is_prefix and not start_path.exists():
        prefix_complete = json.loads((SHARED / "complete.json").read_text())
        assert prefix_complete["identity"] == dict(common=common, phase="prefix", cycle_peak=1.)
        start_path = SHARED / "resume.pt"
        assert start_path.is_file()
    if start_path.exists():
        state = torch.load(start_path, map_location="cpu", weights_only=False)
        assert state["identity"]["common"] == common
        if start_path == checkpoint_path:
            assert state["identity"] == spec
            step, history, snapshots, elapsed = (state[k] for k in ("step", "history", "snapshots", "elapsed"))
            assert first_update <= step <= last_update and len(history) == step - first_update
        else:
            assert state["identity"]["phase"] == "prefix" and state["step"] == PREFIX_STEPS
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["np_rng"])
        random.setstate(state["python_rng"])
        print(f"RESTORED {phase} step={step} from={start_path}", flush=True)
        del state

    compiled = torch.compile(model, dynamic=True)
    started = time.monotonic()
    last_save = started
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)

    def save():
        state = dict(identity=spec, step=step, history=history, snapshots=snapshots,
                     elapsed=elapsed + time.monotonic() - started,
                     model=model.state_dict(), optimizer=optimizer.state_dict(),
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                     np_rng=np.random.get_state(), python_rng=random.getstate())
        temp = folder / "resume.next.pt"
        torch.save(state, temp)
        temp.replace(checkpoint_path)
        atomic_json(folder / "progress.json", dict(step=step, last_step=last_update,
                    snapshots=len(snapshots), elapsed=state["elapsed"]))

    def evaluate(row):
        snap = dict(index=len(snapshots), update=step, row=row, epoch=targets_at(row) / U)
        for split in (("val",) if is_prefix else ("calib", "val")):
            path = folder / f"snapshot_{len(snapshots):03d}_{split}_logp.f32"
            meta = cim_train.evaluate(compiled, split, batch_size, path)
            logp = np.memmap(path, dtype=np.float32, mode="r")
            meta["nll"] = float(-logp.mean(dtype=np.float64))
            assert math.isfinite(meta["nll"]), path
            snap[split] = meta
        snapshots.append(snap)
        atomic_json(folder / "snapshots.json", snapshots)
        print(f"VALIDATION {phase} update={step} epoch={snap['epoch']:.6f} nll={snap['val']['nll']:.8f}",
              flush=True)

    print(json.dumps(dict(phase=phase, recipe=RECIPE, elr=elr, wd=wd, peak=peak,
                          batch_size=batch_size, torch=torch.__version__,
                          gpu=torch.cuda.get_device_name())), flush=True)
    if is_prefix and step == 0 and not snapshots:
        evaluate(0)
    cycle_start = snapshots[-1]["row"] if snapshots and not is_prefix else HALF
    for index in range(step, last_update):
        start, end = BATCHES[index]
        cycle_end = ENDS[len(snapshots)] if not is_prefix else HALF
        lr, decay = learning_rates(index, end, cycle_start, cycle_end, peak)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr
            group["weight_decay"] = group["initial_wd"] * decay

        ids = loader.ids(start, end - start)
        count = sum(min(cim_train.L, U - row * cim_train.L) for row in ids)
        assert count == targets_at(end) - targets_at(start)
        nll = 0.
        for begin in range(0, len(ids), batch_size):
            x, y = loader.get(ids[begin:begin + batch_size])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = compiled(x, y, reduction="none").sum() / count
            loss.backward()
            nll += float(loss.detach())
        if not math.isfinite(nll):
            save()
            raise RuntimeError(f"Nonfinite training NLL at update {index + 1}")

        optimizer.step()
        model.zero_grad(set_to_none=True)
        step = index + 1
        epoch = targets_at(end) / U
        history.append((step, epoch, count, lr, decay, nll))
        if step % 40 == 0 or end in eval_rows:
            print(f"PROGRESS {phase} update={step}/{last_update} epoch={epoch:.6f} train_nll={nll:.6f}",
                  flush=True)
        if end in eval_rows:
            evaluate(end)
            cycle_start = end
        if time.monotonic() - last_save >= 300:
            save()
            last_save = time.monotonic()
        if step < last_update and (stopping or time.monotonic() - started > soft_seconds):
            save()
            print("SAFE_STOP", phase, step, flush=True)
            raise SystemExit(75)

    assert sum(r[2] for r in history) == targets_at(end_rows) - (0 if is_prefix else targets_at(HALF))
    assert [p["row"] for p in snapshots] == ([0] if is_prefix else []) + sorted(eval_rows)
    save()
    write_training_csv(folder, history)
    atomic_json(complete, dict(identity=spec, step=step, rows=end_rows, snapshots=snapshots,
                               elapsed_seconds=elapsed + time.monotonic() - started))
    print(f"COMPLETE {phase} updates={step} snapshots={len(snapshots)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--soft-seconds", type=int, default=3900)
    args = parser.parse_args()
    run(args.phase, args.soft_seconds)
