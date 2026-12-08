"""Train one shared prefix and fork it into M independently shuffled branches."""
import argparse
import hashlib
import json
import math
import random
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reproduction/cim_high"))
from cim_common import DATA, E, L, ROOT, U, atomic_json, digest, schedule, targets_at
from cim_train import Rows, evaluate
from multi_plan import DEPTHS, HEADS, OUT, WIDTH, architecture, plan, tasks


def upstream_arch(spec):
    source_path = ROOT / "upstream/train.py"
    source = source_path.read_text().split("torch.backends.cuda.matmul.allow_tf32 = True")[0]
    start = source.index("parser = argparse.ArgumentParser")
    stop = source.index("# =============================================================================\n# Hyperparameters")
    args = SimpleNamespace(U=20, d=spec["depth"], R=spec["recipe_epochs"], elr=None, wd=None,
                           device_batch_size=40)
    source = source[:start] + source[stop:]
    source = source.replace("_fa3 = _load_fa3()", "_fa3 = None  # fixed SDPA backend")
    ns = {"args": args, "__name__": "shared_prefix_multi_upstream"}
    exec(compile(source, str(source_path), "exec"), ns)
    return ns


def recipe_schedule(spec):
    half, ends, batches = schedule(spec["recipe_rows"])
    prefix = spec["prefix_rows"]
    adjusted = []
    for start, stop in batches:
        if start < prefix < stop:
            adjusted.extend(((start, prefix), (prefix, stop)))
        else:
            adjusted.append((start, stop))
    assert prefix == 0 or any(stop == prefix for _, stop in adjusted)
    return half, ends, adjusted


def source_hashes():
    files = (Path(__file__), Path(__file__).with_name("multi_plan.py"),
             ROOT / "upstream/train.py", ROOT / "reproduction/cim_high/cim_train.py",
             ROOT / "reproduction/cim_high/cim_common.py")
    return {str(path.relative_to(ROOT)): digest(path) for path in files}


def stage(spec, name, seed, initial, deadline):
    folder = OUT / f"d{spec['depth']}_w{spec['width']}" / f"m{spec['M']}" / f"p{spec['prefix_percent']:02d}" / name
    folder.mkdir(parents=True, exist_ok=True)
    complete = folder / "complete.json"
    if complete.exists():
        assert json.loads(complete.read_text())["spec"] == spec
        print("PRESERVE_COMPLETE", spec["run_id"], name, flush=True)
        return

    half, ends, batches = recipe_schedule(spec)
    prefix = spec["prefix_rows"]
    prefix_updates = next((j for j, (_, end) in enumerate(batches, 1) if end == prefix), 0)
    limit = prefix_updates if name == "prefix" else len(batches)
    q = spec["recipe_rows"]
    init_seed = 0 if name == "prefix" else seed
    torch.manual_seed(init_seed)
    np.random.seed(init_seed)
    random.seed(init_seed)
    ns = upstream_arch(spec)
    config = ns["GPTConfig"](n_layer=spec["depth"], n_head=spec["heads"], n_embd=spec["width"])
    with torch.device("meta"):
        model = ns["GPT"](config)
    model.to_empty(device="cuda")
    model.init_weights()
    n = spec["N"]
    r = spec["recipe_epochs"]
    elr = 3.953e4 * U**-1.0141 * n**0.2735 * r**0.1199
    wd = 107.5 * U**-0.8702 * n**0.3978 * r**0.6600
    optimizer = model.setup_optimizer(elr / wd, wd)
    measured_n = model.num_params()
    assert abs(measured_n - n) <= 4096, (measured_n, n)

    restart = folder / "state.pt"
    checkpoints = restart if restart.exists() else initial
    completed = 0
    snapshots = []
    if checkpoints is not None:
        state = torch.load(checkpoints, map_location="cuda", weights_only=False)
        assert state["spec"] == spec
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        completed = state["completed"]
        if checkpoints == restart:
            assert state["stage"] == name and state["seed"] == seed
            snapshots = state["snapshots"]
            torch.set_rng_state(state["rng"].cpu())
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        else:
            assert state["stage"] == "prefix" and completed == prefix_updates
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
        del state

    snapshot_rows = set(ends)
    if name == "prefix":
        snapshot_rows.add(prefix)
    batch_size = ns["device_batch_size"]
    compiled = torch.compile(model, dynamic=True)
    warmup = max(1, min(200, len(batches) // 10))
    loader = Rows(seed if name != "prefix" else 0)
    last_save = time.monotonic()

    def checkpoint():
        tmp = restart.with_suffix(".tmp")
        torch.save(dict(spec=spec, stage=name, seed=seed, completed=completed,
                        model=model.state_dict(), optimizer=optimizer.state_dict(),
                        snapshots=snapshots, rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state()), tmp)
        tmp.replace(restart)

    signal_stop = [False]
    old_handler = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *_: signal_stop.__setitem__(0, True))
    print(json.dumps(dict(run=spec["run_id"], stage=name, seed=seed, updates=limit,
                          warmup=warmup, elr=elr, wd=wd, batch_size=batch_size,
                          device=torch.cuda.get_device_name(), params=measured_n)), flush=True)
    try:
        for i, (start, end) in enumerate(batches[completed:limit], completed):
            if i < warmup:
                lr_factor = wd_factor = (i + 1) / warmup
            elif end <= half:
                lr_factor = wd_factor = 1.0
            else:
                cycle_end = next(j for j in ends if end <= j)
                cycle_index = ends.index(cycle_end)
                cycle_start = ends[cycle_index - 1] if cycle_index else half
                phase = (end - cycle_start) / (cycle_end - cycle_start)
                lr_factor = 1 - 0.92 * phase
                wd_factor = 0.7 + 0.3 * phase
            for group in optimizer.param_groups:
                group["lr"] = group["initial_lr"] * lr_factor
                group["weight_decay"] = group["initial_wd"] * wd_factor
            ids = loader.ids(start, end - start)
            valid = sum(min(L, U - row * L) for row in ids)
            loss_sum = 0.0
            for at in range(0, len(ids), batch_size):
                x, y = loader.get(ids[at:at + batch_size])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = compiled(x, y, reduction="none").sum() / valid
                loss.backward()
                loss_sum += float(loss.detach())
            if not math.isfinite(loss_sum):
                checkpoint()
                raise RuntimeError(f"Nonfinite loss in {name}, update {i+1}")
            optimizer.step()
            model.zero_grad(set_to_none=True)
            completed = i + 1
            if end in snapshot_rows:
                snap = dict(row=end, epoch=targets_at(end) / U, update=completed,
                            seed=seed, stage=name)
                for split in ("calib", "val"):
                    snap[split] = evaluate(compiled, split, batch_size,
                                           folder / f"row{end}_{split}_logp.f32")
                snapshots.append(snap)
            if completed % 20 == 0 or end in ends or completed == limit:
                print(f"PROGRESS {spec['run_id']} {name} seed={seed} {completed}/{limit} "
                      f"row={end} loss={loss_sum:.6f}", flush=True)
            now = time.monotonic()
            if now - last_save > 150 or end in snapshot_rows or signal_stop[0] or now >= deadline:
                checkpoint()
                last_save = now
            if signal_stop[0] or now >= deadline:
                print("SAFE_STOP; restart checkpoint saved", flush=True)
                raise SystemExit(75)
        checkpoint()
        atomic_json(complete, dict(spec=spec, stage=name, seed=seed, updates=completed,
                                   rows=batches[completed-1][1], snapshots=snapshots,
                                   data_manifest=json.loads((DATA.parent / "data_manifest.json").read_text()),
                                   source_sha256=source_hashes()))
        print(f"COMPLETE {spec['run_id']} {name} seed={seed}", flush=True)
    finally:
        signal.signal(signal.SIGTERM, old_handler)


def run(index, seconds):
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    manifest = json.loads((DATA.parent / "data_manifest.json").read_text())
    for split in ("train", "calib", "val"):
        path = DATA / f"{split}.bin"
        assert path.stat().st_size == manifest[split]["tokens"] * 2
        assert digest(path) == manifest[split]["sha256"]
    spec = tasks()[index]
    group = OUT / f"d{spec['depth']}_w{spec['width']}" / f"m{spec['M']}" / f"p{spec['prefix_percent']:02d}"
    group.mkdir(parents=True, exist_ok=True)
    if (group / "complete.json").exists():
        assert json.loads((group / "complete.json").read_text())["spec"] == spec
        print("PRESERVE_COMPLETE_GROUP", spec["run_id"], flush=True)
        return
    identity = dict(spec=spec, data_manifest=manifest, code_sha256=source_hashes(),
                    recipe="U=20M exact target positions per epoch; reshuffle all rows each epoch",
                    optimizer="upstream Muon + AdamW, BF16 forward, original muP optimizer setup",
                    fork="clone all shared model and optimizer state; independent data seed per member")
    identity_path = group / "identity.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            unfinished_files = list(group.rglob("state.pt")) + list(group.rglob("complete.json"))
            assert not unfinished_files, "Refusing source/config change after checkpoint creation"
            atomic_json(identity_path, identity)
    else:
        atomic_json(identity_path, identity)
    deadline = time.monotonic() + seconds
    signal.signal(signal.SIGTERM, lambda *_: None)
    prefix_folder = group / "prefix"
    stage(spec, "prefix", 0, None, deadline)
    prefix_state = prefix_folder / "state.pt"
    assert prefix_state.is_file()
    for seed in range(spec["M"]):
        stage(spec, f"branch{seed}", seed, prefix_state, deadline)
    atomic_json(group / "complete.json", dict(spec=spec, prefix="prefix/complete.json",
                                               branches=[f"branch{s}/complete.json" for s in range(spec["M"])],
                                               source_sha256=source_hashes()))
    print("COMPLETE_GROUP", spec["run_id"], flush=True)


def gate():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    for depth in DEPTHS:
        spec = plan(depth, 2, 20)
        ns = upstream_arch(spec)
        config = ns["GPTConfig"](n_layer=depth, n_head=HEADS, n_embd=WIDTH)
        with torch.device("meta"):
            model = ns["GPT"](config)
        model.to_empty(device="cuda")
        model.init_weights()
        assert abs(model.num_params() - spec["N"]) <= 4096
        model.train()
        rows = Rows(0)
        x, y = rows.get([0])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, y)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer = model.setup_optimizer(1.0, 0.01)
        optimizer.step()
        print("ARCH_GATE_OK", depth, architecture(depth, WIDTH)["N"], float(loss.detach()), flush=True)
        del model, optimizer, x, y, loss
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("train", "gate"))
    parser.add_argument("--index", type=int)
    parser.add_argument("--seconds", type=int, default=36000)
    args = parser.parse_args()
    gate() if args.mode == "gate" else run(args.index, args.seconds)


if __name__ == "__main__":
    main()
