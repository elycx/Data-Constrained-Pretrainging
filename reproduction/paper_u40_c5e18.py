"""Run and extend one upstream cyclic trajectory, with joint snapshot weight fits."""

import argparse
import csv
import hashlib
from importlib import import_module
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace

from cim_common import ROOT, atomic_json


OUT = ROOT / "reproduction/outputs/paper_u40_c5e18"
DATA_ROOT = ROOT / "reproduction/outputs/u3040_law/U40000000"
DATA = DATA_ROOT / "data"
UPSTREAM = ROOT / "upstream/train.py"
PIN = "43e3588795c96b161909f09e56b87316f1579770"
FA3 = "de87b9b5af06dd9984df595bef90b2eba44b181a"
PAPER = "https://arxiv.org/abs/2610.37842"
U = 40_000_000
C = 5 * 10**18
M = 1
SEED = 0
GLOBAL_BATCH = 491_520
SPLITS = ("calib", "val")
STOP = False


def read_json(path):
    return json.loads(path.read_text())


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def published_loss(n, r):
    return (2.18 + 165 / n**0.298 + 1759 / (U * r)**0.408
            + 117 * (r - 1)**0.0791 * (n / U**3.04)**0.162)


def configuration():
    candidates = []
    for depth in range(6, 29):
        parameters = 49152 * depth**3 + 3219456 * depth
        # R/2 must be even so the continuation adds an integer number of cycles.
        for epochs in range(4, C // (6 * U * parameters) + 1, 4):
            candidates.append((published_loss(parameters, epochs), depth, parameters, epochs))
    prediction, depth, n, epochs = min(candidates)
    steps = U // GLOBAL_BATCH
    u_eff = steps * GLOBAL_BATCH
    elr = float(f"{3.953e4 * U**-1.0141 * n**0.2735 * epochs**0.1199:.4g}")
    wd = float(f"{107.5 * U**-0.8702 * n**0.3978 * epochs**0.6600:.4g}")
    base_cycles = epochs // 2
    extension_cycles = base_cycles // 2
    total_epochs = epochs + extension_cycles
    return dict(paper=PAPER, upstream_commit=PIN, upstream_train_sha256=sha256(UPSTREAM),
                torch="2.10.0+cu130", flash_attention_3_revision=FA3, U=U, effective_U=u_eff,
                C=C, M=M, seed=SEED, depth=depth, width=64 * depth, N=n, base_epochs=epochs,
                total_epochs=total_epochs, steps_per_epoch=steps, base_steps=steps * epochs,
                total_steps=steps * total_epochs, global_batch=GLOBAL_BATCH,
                device_batch_size=24, warmup_steps=min(200, steps * epochs // 10),
                prefix_epochs=base_cycles, base_cycles=base_cycles, extension_cycles=extension_cycles,
                total_cycles=base_cycles + extension_cycles, elr=elr, wd=wd, lr_multiplier=elr / wd,
                nominal_base_flops=6 * U * n * epochs, effective_base_flops=6 * u_eff * n * epochs,
                effective_extended_flops=6 * u_eff * n * total_epochs, law_prediction=prediction,
                allocation_rule="Minimize paper Eq. 3 with M=1 at 6UNR <= C; integer depths 6–28 and R divisible by four.",
                fit="Joint nonnegative simplex maximum likelihood on every eligible calibration snapshot.",
                data=read_json(DATA_ROOT / "data_manifest.json"))


def plan():
    expected = configuration()
    path = OUT / "plan.json"
    if path.exists():
        assert read_json(path) == expected, "The frozen training plan does not match the source"
    else:
        commit = subprocess.check_output(["git", "-C", UPSTREAM.parent, "rev-parse", "HEAD"], text=True).strip()
        assert commit == PIN
        for split, record in expected["data"].items():
            path_to_split = DATA / f"{split}.bin"
            assert path_to_split.stat().st_size == 2 * record["tokens"]
            assert sha256(path_to_split) == record["sha256"]
        assert expected["data"]["train"]["tokens"] == U
        atomic_json(path, expected)
    return expected


def upstream(cfg):
    source = UPSTREAM.read_text()
    cli_start = source.index("parser = argparse.ArgumentParser(")
    cli_end = source.index("# Hyperparameters", cli_start)
    train_start = source.index("val_data = TokenRows(", cli_end)
    source = source[:cli_start] + "\n" * source[cli_start:cli_end].count("\n") + source[cli_end:train_start]
    # Load the original kernel artifact from the verified local cache on offline workers.
    assert source.count("_fa3 = _load_fa3()") == 1
    source = source.replace("_fa3 = _load_fa3()", "_fa3 = pinned_fa3")
    module = ModuleType("paper_u40_pinned_upstream")
    module.__file__ = str(UPSTREAM)
    sys.modules[module.__name__] = module
    module.args = SimpleNamespace(U=U / 1e6, d=cfg["depth"], R=cfg["base_epochs"],
                                  elr=None, wd=None, device_batch_size=cfg["device_batch_size"])
    module.pinned_fa3 = import_module("flash_attention_3.flash_attn_interface")
    exec(compile(source, str(UPSTREAM), "exec"), module.__dict__)
    assert module._fa3 is not None, "The pinned upstream FlashAttention-3 kernel did not load"
    actual = (module.N, module.U_eff, module.total_steps, module.precycle_steps,
              module.warmup_steps, module.elr, module.wd)
    expected = (cfg["N"], cfg["effective_U"], cfg["base_steps"],
                cfg["prefix_epochs"] * cfg["steps_per_epoch"], cfg["warmup_steps"], cfg["elr"], cfg["wd"])
    assert actual == expected
    for offset in (1, cfg["steps_per_epoch"]):
        assert module.get_lr_wd_multipliers(cfg["base_steps"] + offset) == (
            module.get_lr_wd_multipliers(module.precycle_steps + offset))
    return module


def stage_count(cfg, stage):
    return cfg["base_cycles"] if stage == "base" else cfg["total_cycles"]


def snapshot_dir(cycle):
    return OUT / "snapshots" / f"cycle_{cycle:03d}"


def snapshots(cfg):
    points = []
    plan_hash = sha256(OUT / "plan.json")
    for folder in sorted((OUT / "snapshots").glob("cycle_*")):
        row = read_json(folder / "snapshot.json")
        cycle = len(points) + 1
        assert folder == snapshot_dir(cycle) and row["cycle"] == cycle
        assert row["step"] == (cfg["prefix_epochs"] + cycle) * cfg["steps_per_epoch"]
        assert (folder / row["model_file"]).stat().st_size == row["checkpoint_bytes"]
        assert row["plan_sha256"] == plan_hash
        points.append(row)
    return points


def save_torch(torch, value, path):
    with path.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())


def checkpoints_state(torch, optimizer, loader, x, y, step, identity):
    import numpy as np

    return dict(identity=identity, step=step, optimizer=optimizer.state_dict(),
                loader=dict(epoch=loader.epoch, position=loader.pos, permutation=loader.perm,
                            prefetched_x=x.cpu(), prefetched_y=y.cpu()),
                rng=dict(torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all(),
                         numpy=np.random.get_state(), python=random.getstate()))


def restore(torch, model, optimizer, loader, state_path, model_path, identity):
    import numpy as np

    state = torch.load(state_path, mmap=True, map_location="cpu", weights_only=False)
    assert state["identity"] == identity, "Incompatible checkpoint identity"
    model_state = (state["model"] if state_path == model_path
                   else torch.load(model_path, mmap=True, map_location="cpu", weights_only=True))
    model.load_state_dict(model_state)
    optimizer.load_state_dict(state["optimizer"])
    cursor = state["loader"]
    loader.epoch, loader.pos = cursor["epoch"], cursor["position"]
    loader.perm = cursor["permutation"].clone()
    assert (loader.epoch - 1) * loader.steps_per_epoch + loader.pos == (
        state["step"] * (GLOBAL_BATCH // (loader.B * 2048)) + 1)
    torch.set_rng_state(state["rng"]["torch"])
    torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    np.random.set_state(state["rng"]["numpy"])
    random.setstate(state["rng"]["python"])
    print("RESTORED", state["step"], state_path, flush=True)
    return state["step"], cursor["prefetched_x"].cuda(), cursor["prefetched_y"].cuda()


def clear_recovery(path):
    if path.exists():
        # This is a superseded temporary optimizer state, not a model snapshot.
        with path.open("r+b") as handle:
            handle.truncate(0)
        path.unlink()


def start_state(points, prefix):
    if not points:
        return (prefix, prefix) if prefix.exists() else None
    last = points[-1]
    folder = snapshot_dir(last["cycle"])
    weights = folder / last["model_file"]
    return (weights, weights) if last["full_checkpoint"] else (folder / "resume.pt", weights)


def publish_snapshot(cfg, official, identity, model, optimizer, loader, compiled, heldout, x, y, step, train_loss):
    import numpy as np

    torch = official.torch
    epoch = step // cfg["steps_per_epoch"]
    cycle = epoch - cfg["prefix_epochs"]
    end_point = cycle in (cfg["base_cycles"], cfg["total_cycles"])
    target = snapshot_dir(cycle)
    assert not target.exists()
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=target.parent) as pending:
        folder = Path(pending)
        measurements = {}
        for split, data in heldout.items():
            nll = official.per_token_nll(compiled, data).numpy()
            assert nll.dtype == np.float16 and np.isfinite(nll).all()
            path = folder / f"{split}_nll.f16"
            nll.tofile(path)
            measurements[split] = dict(tokens=nll.size, nll=float(nll.mean(dtype=np.float64)),
                                       sha256=hashlib.sha256(nll).hexdigest())
        state = checkpoints_state(torch, optimizer, loader, x, y, step, identity)
        model_file = "checkpoint.pt" if end_point else "model.pt"
        if end_point:
            save_torch(torch, dict(state, model=model.state_dict()), folder / model_file)
        else:
            save_torch(torch, model.state_dict(), folder / model_file)
            save_torch(torch, state, folder / "resume.pt")
        row = dict(cycle=cycle, epoch=epoch, step=step, train_nll=train_loss,
                   calibration=measurements["calib"], validation=measurements["val"],
                   model_file=model_file, full_checkpoint=end_point,
                   checkpoint_bytes=(folder / model_file).stat().st_size,
                   plan_sha256=identity["plan_sha256"])
        atomic_json(folder / "snapshot.json", row)
        folder.rename(target)
    if cycle > 1:
        clear_recovery(snapshot_dir(cycle - 1) / "resume.pt")
    clear_recovery(OUT / "work" / "prefix_resume.pt")
    print(f"SNAPSHOT {cycle}/{cfg['total_cycles']} epoch={epoch} "
          f"val={row['validation']['nll']:.6f} calib={row['calibration']['nll']:.6f}", flush=True)


def request_stop(*_):
    global STOP
    STOP = True


def train(cfg, stage, prefix_probe=False):
    import numpy as np
    import torch

    count = stage_count(cfg, stage)
    points = snapshots(cfg)
    if len(points) >= count:
        print("TRAINING_ALREADY_COMPLETE", stage, count, flush=True)
        return
    if stage == "extended":
        assert len(points) >= cfg["base_cycles"] and (OUT / "base_fit.json").is_file()
    assert torch.__version__ == cfg["torch"] and torch.cuda.is_bf16_supported()
    assert "H100" in torch.cuda.get_device_name()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    official = upstream(cfg)
    identity = dict(plan_sha256=sha256(OUT / "plan.json"), torch=str(torch.__version__),
                    cuda=torch.version.cuda, attention="FlashAttention-3", fa3_revision=FA3)
    (OUT / "snapshots").mkdir(exist_ok=True)
    (OUT / "work").mkdir(exist_ok=True)
    prefix = OUT / "work" / "prefix_resume.pt"
    batch = official.device_batch_size
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model_config = official.GPTConfig(n_layer=cfg["depth"], n_head=cfg["depth"], n_embd=cfg["width"])
    with torch.device("meta"):
        model = official.GPT(model_config)
    model.to_empty(device="cuda")
    model.init_weights()
    assert abs(model.num_params() / cfg["N"] - 1) < 1e-3
    optimizer = model.setup_optimizer(official.lr_mult, official.wd)
    compiled = torch.compile(model, dynamic=False)
    heldout = {split: official.TokenRows(DATA / f"{split}.bin") for split in SPLITS}
    loader = official.DataLoader(DATA / "train.bin", batch, max_tokens=official.U_eff + official.SEQ_LEN,
                                 seed=SEED)
    assert loader.steps_per_epoch == official.steps_per_epoch * official.grad_accum_steps
    checkpoint = start_state(points, prefix)
    if checkpoint:
        completed, x, y = restore(torch, model, optimizer, loader, *checkpoint, identity)
    else:
        completed = 0
        x, y = next(loader)
    stop_step = cfg["base_steps"] if stage == "base" else cfg["total_steps"]
    if prefix_probe:
        assert stage == "base"
        stop_step = cfg["steps_per_epoch"]
        if completed >= stop_step:
            print("FIRST_EPOCH_ALREADY_COMPLETE", completed, flush=True)
            return
    assert completed < stop_step
    print("TRAIN_START", stage, completed, stop_step, identity, "GPU", torch.cuda.get_device_name(),
          "batch", batch, flush=True)
    t0 = time.monotonic()
    for step in range(completed + 1, stop_step + 1):
        lr, wd = official.get_lr_wd_multipliers(step)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr
            group["weight_decay"] = group["initial_wd"] * wd
        train_loss = torch.zeros((), device="cuda")
        for _ in range(official.grad_accum_steps):
            with official.autocast_ctx:
                loss = compiled(x, y)
            (loss / official.grad_accum_steps).backward()
            train_loss += loss.detach() / official.grad_accum_steps
            x, y = next(loader)
        optimizer.step()
        model.zero_grad(set_to_none=True)
        end_epoch = step % official.steps_per_epoch == 0
        if end_epoch or step == completed + 1:
            value = float(train_loss.item())
            if not math.isfinite(value):
                raise RuntimeError(f"Nonfinite training NLL at update {step}")
            print(f"TRAIN {step}/{stop_step} epoch={step/official.steps_per_epoch:.2f} "
                  f"nll={value:.6f} minutes={(time.monotonic()-t0)/60:.2f}", flush=True)
        if step > official.precycle_steps and end_epoch:
            publish_snapshot(cfg, official, identity, model, optimizer, loader, compiled, heldout, x, y, step, value)
        elif (step <= official.precycle_steps and
              (step % 600 == 0 or step == official.precycle_steps or step == stop_step or STOP)):
            state = checkpoints_state(torch, optimizer, loader, x, y, step, identity)
            pending = prefix.with_suffix(".tmp")
            save_torch(torch, dict(state, model=model.state_dict()), pending)
            pending.replace(prefix)
            print("PREFIX_CHECKPOINT", step, prefix, flush=True)
        if STOP and step < stop_step:
            raise SystemExit(75)
    if prefix_probe:
        assert prefix.is_file()
        print("FIRST_EPOCH_COMPLETE", stop_step, flush=True)
        return
    assert len(snapshots(cfg)) == count
    print("TRAIN_COMPLETE", stage, count, flush=True)


def nll_at(row, split):
    import numpy as np

    meta = row["validation" if split == "val" else "calibration"]
    raw = np.memmap(snapshot_dir(row["cycle"]) / f"{split}_nll.f16", mode="r", dtype=np.float16)
    assert len(raw) == meta["tokens"] and hashlib.sha256(raw).hexdigest() == meta["sha256"]
    assert abs(raw.mean(dtype=np.float64) - meta["nll"]) < 1e-10
    return raw


def score(cfg, stage):
    import numpy as np
    import torch
    from cim_fine.cim_select import Fits

    output = OUT / f"{stage}_fit.json"
    if output.exists():
        print("FIT_ALREADY_COMPLETE", stage, flush=True)
        return
    count = stage_count(cfg, stage)
    points = snapshots(cfg)[:count]
    assert len(points) == count
    ids = [f"cycle-{row['cycle']:03d}" for row in points]
    calibration = np.stack([-nll_at(row, "calib").astype(np.float32) for row in points])
    fits = Fits(calibration, ids, OUT / "work" / f"{stage}_solver")
    result = fits.fit(list(range(count)))
    weights = np.asarray(result["weights"])
    assert len(weights) == count and np.all(weights >= 0) and math.isclose(weights.sum(), 1, abs_tol=1e-12)
    if stage == "extended":
        padded = np.pad(read_json(OUT / "base_fit.json")["weights"], (0, cfg["extension_cycles"]))
        assert result["loss"] <= fits.loss(list(range(count)), padded) + 1e-10
    del fits, calibration
    split_nlls = [nll_at(row, "val") for row in points]
    total = 0.0
    log_weights = torch.as_tensor(weights, device="cuda", dtype=torch.float64).log()
    for start in range(0, len(split_nlls[0]), 262144):
        batch = np.stack([array[start:start + 262144] for array in split_nlls])
        tensor = torch.as_tensor(batch, device="cuda", dtype=torch.float64)
        total += float(-torch.logsumexp(log_weights[:, None] - tensor, dim=0).sum())
    val = total / len(split_nlls[0])
    result.update(stage=stage, snapshot_count=count, validation_nll=val,
                  plan_sha256=sha256(OUT / "plan.json"), measured_positive_weights=int((weights > 1e-10).sum()),
                  checkpoint=str(snapshot_dir(count) / "checkpoint.pt"))
    atomic_json(output, result)
    print("FIT_COMPLETE", stage, count, "calib", result["loss"], "val", val, "gap", result["gap"], flush=True)


def report(cfg):
    import numpy as np
    import torch
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fits = {stage: read_json(OUT / f"{stage}_fit.json") for stage in ("base", "extended")}
    points = snapshots(cfg)
    assert len(points) == cfg["total_cycles"]
    for stage, fit in fits.items():
        path = Path(fit["checkpoint"])
        saved = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
        assert saved["step"] == (cfg["prefix_epochs"] + fit["snapshot_count"]) * cfg["steps_per_epoch"]
        assert saved["optimizer"]["state"] and saved["model"]
        assert set(saved["rng"]) == {"python", "numpy", "torch", "cuda"}
        assert set(saved["loader"]) == {"epoch", "position", "permutation", "prefetched_x", "prefetched_y"}
        del saved
    with (OUT / "snapshots.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["cycle", "epoch", "step", "validation_nll", "calibration_nll", "base_weight",
                         "extended_weight", "model_checkpoint"])
        for idx, row in enumerate(points):
            base = fits["base"]["weights"]
            writer.writerow([row["cycle"], row["epoch"], row["step"], row["validation"]["nll"],
                             row["calibration"]["nll"], base[idx] if idx < len(base) else "",
                             fits["extended"]["weights"][idx], snapshot_dir(row["cycle"]) / row["model_file"]])
    cycles = np.arange(1, len(points) + 1)
    boundary = cfg["base_cycles"] + 0.5
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10.8, 6.0), layout="constrained")
    colors = ("#237481", "#bf5b35")
    limit = max(max(fit["weights"]) for fit in fits.values()) * 1.15
    for axis, (stage, fit), color in zip(axes, fits.items(), colors):
        count = fit["snapshot_count"]
        axis.bar(cycles[:count], fit["weights"], color=color, width=0.76)
        axis.axvline(boundary, color="#697583", linestyle="--", linewidth=1)
        axis.set(ylim=(0, limit), xlim=(0.25, len(points)+0.75), ylabel="Mixture weight")
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.set_title(f"{count} snapshots · {stage} fit · validation NLL {fit['validation_nll']:.5f}", loc="left")
    axes[-1].set_xlabel("Snapshot cycle index")
    axes[-1].set_xticks([1, *range(10, len(points) + 1, 10)])
    fig.suptitle("Calibration-fitted snapshot weights · U=40M, d=16, M=1")
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"snapshot_weights.{suffix}", dpi=180)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(10.8, 4.5), layout="constrained")
    validation = [row["validation"]["nll"] for row in points]
    n = cfg["base_cycles"]
    axis.plot(cycles[:n], validation[:n], "o-", color=colors[0], ms=3, label="Base trajectory")
    axis.plot(cycles[n-1:], validation[n-1:], "o-", color=colors[1], ms=3, label="Continued trajectory")
    axis.axvline(boundary, color="#697583", linestyle="--", linewidth=1)
    axis.set_xticks([1, *range(10, len(points) + 1, 10)])
    axis.set_xlim(0.5, len(points) + 0.5)
    axis.grid(axis="y", alpha=0.25)
    axis.set(xlabel=f"Snapshot cycle index after the {cfg['prefix_epochs']}-epoch prefix",
             ylabel="Validation NLL (nats)", title="Validation NLL at every snapshot")
    axis.legend(frameon=False, loc="lower right")
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"validation_curve.{suffix}", dpi=180)
    plt.close(fig)
    per_fit = {}
    for stage, fit in fits.items():
        weights = np.asarray(fit["weights"])
        order = np.argsort(-weights)[:5]
        slices = np.array_split(weights, 4)
        per_fit[stage] = dict(snapshot_count=len(weights), calibration_nll=fit["loss"],
                              validation_nll=fit["validation_nll"], solver_gap=fit["gap"],
                              positive_weights=fit["measured_positive_weights"],
                              quartile_masses=[float(group.sum()) for group in slices],
                              top_weights=[dict(cycle=int(i)+1, weight=float(weights[i])) for i in order],
                              last_snapshot_nll=validation[len(weights)-1],
                              checkpoint=fit["checkpoint"])
    best_index = int(np.argmin(validation))
    result_path = OUT / "results.json"
    completed_at = (read_json(result_path)["time_completed"] if result_path.exists()
                    else time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    atomic_json(result_path, dict(fits=per_fit, snapshot_count=len(points),
                best_single=dict(cycle=best_index+1, validation_nll=validation[best_index]),
                time_completed=completed_at))
    print("REPORT_COMPLETE", OUT / "results.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    commands.add_parser("report")
    trainer = commands.add_parser("train")
    trainer.add_argument("stage", choices=("base", "extended"))
    trainer.add_argument("--first-epoch", action="store_true")
    commands.add_parser("score").add_argument("stage", choices=("base", "extended"))
    args = parser.parse_args()
    cfg = plan()
    if args.command == "plan":
        print(json.dumps(cfg, indent=2))
    elif args.command == "train":
        train(cfg, args.stage, args.first_epoch)
    elif args.command == "score":
        score(cfg, args.stage)
    else:
        report(cfg)


if __name__ == "__main__":
    main()
