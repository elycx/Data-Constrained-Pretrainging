"""Resume d9 seed 0 just before its first cycle and vary the weight-decay endpoint."""
import argparse
import math
from pathlib import Path

from cim_common import DATA, E, L, ROOT, U, atomic_json, digest, targets_at
from cycle_budget_d9_m import OUT as EXPERIMENT, PLAN as ORIGINAL_PLAN
from cycle_budget_followup import batches_for
from cycle_start_transfer import read_json, write_csv

OUT = EXPERIMENT / "peak_wd_probe"
PLAN = OUT / "plan.json"
ORIGINAL = EXPERIMENT / "m1-s0/complete.json"
PREFIX = OUT / "prefix.pt"
RECOVERED = OUT / "original_precycle.pt"
ARCHIVED = Path("/mnt/oss/.trash/2026-12-08-03/6457782-6457819-resume.pt")
ARCHIVED_UPDATE = 2490
CYCLES = 10
PERCENTAGES = (0, 5, 10)


def cycle_factors(fraction, percent):
    return 1. - .92 * fraction, .7 + (.3 + percent / 100) * fraction


def freeze_plan():
    original = read_json(ORIGINAL)["identity"]
    training = read_json(ORIGINAL_PLAN)
    spec = original["spec"]
    assert spec == training["cases"][0]["trajectories"][0]["spec"]
    assert (spec["depth"], spec["seed"], spec["prefix_epochs"], spec["transfer_epochs"]) == (9, 0, 62., 124.)
    assert original["data"] == training["data"] == read_json(DATA.parent / "data_manifest.json")
    for path, sha256 in original["sha256"].items():
        assert digest(ROOT / path) == sha256, path
    for split, meta in original["data"].items():
        path = DATA / f"{split}.bin"
        assert path.stat().st_size == 2 * meta["tokens"] and digest(path) == meta["sha256"], path
    start = spec["prefix_rows"]
    ends = spec["cycle_ends"][:CYCLES]
    assert ends == [start + n * E for n in range(1, CYCLES + 1)]
    batches = batches_for(start, ends)
    first_cycle_update = next(i for i, (_, b) in enumerate(batches, 1) if b == start)
    original_snaps = read_json(ORIGINAL)["snapshots"][:CYCLES]
    assert [(snap["row"], snap["update"]) for snap in original_snaps] == [
        (b, i) for i, (_, b) in enumerate(batches, 1) if b in ends]
    assert ARCHIVED.is_file() and ARCHIVED.stat().st_ino == 6457819
    assert ORIGINAL.parent.stat().st_ino == 6457782
    assert 0 < ARCHIVED_UPDATE < first_cycle_update
    plan = dict(original_sha256=digest(ORIGINAL), original=original, cycle_ends=ends,
                prefix_updates=first_cycle_update, total_updates=len(batches), percentages=list(PERCENTAGES),
                recovered_checkpoint=dict(trash_path=str(ARCHIVED), update=ARCHIVED_UPDATE,
                    epoch=targets_at(batches[ARCHIVED_UPDATE - 1][1]) / U, bytes=ARCHIVED.stat().st_size),
                cycle_wd_start=.7 * spec["wd"],
                cycle_wd_peaks={str(p): spec["wd"] * (1 + p / 100) for p in PERCENTAGES})
    if PLAN.exists():
        assert read_json(PLAN) == plan
    else:
        atomic_json(PLAN, plan)
    print("PLAN", plan["prefix_updates"], plan["total_updates"], plan["cycle_wd_peaks"], flush=True)


def train():
    import random
    import shutil
    import signal
    import socket
    import time

    import numpy as np
    import torch
    from cim_high import cim_train as trainer

    plan = read_json(PLAN)
    original = plan["original"]
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert torch.__version__ == original["torch"]
    for path, sha256 in original["sha256"].items():
        assert digest(ROOT / path) == sha256, path
    spec = original["spec"]
    seed, depth = spec["seed"], spec["depth"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ns = trainer.upstream(depth, spec["reference_epochs"])
    config = ns["GPTConfig"](n_layer=depth, n_head=depth, n_embd=64 * depth)
    with torch.device("meta"):
        model = ns["GPT"](config)
    model.to_empty(device="cuda")
    model.init_weights()
    optimizer = model.setup_optimizer(spec["lr_multiplier"], spec["wd"])
    compiled = torch.compile(model, dynamic=True)
    microbatch = ns["device_batch_size"]
    loader = trainer.Rows(seed)
    start, ends = spec["prefix_rows"], plan["cycle_ends"]
    batches = batches_for(start, ends)
    prefix_updates = plan["prefix_updates"]
    assert batches[prefix_updates - 1][1] == batches[prefix_updates][0] == start
    warmup = spec["warmup_updates"]
    recovered = plan["recovered_checkpoint"]
    if not RECOVERED.exists():
        temp = RECOVERED.with_suffix(".copy")
        shutil.copyfile(recovered["trash_path"], temp)
        assert temp.stat().st_size == recovered["bytes"]
        temp.replace(RECOVERED)
    run_identity = dict(plan_sha256=digest(PLAN), source_sha256=digest(Path(__file__)),
                        original_precycle_sha256=digest(RECOVERED), torch=torch.__version__,
                        attention=original["attention"])
    hardware = dict(gpu=torch.cuda.get_device_name(), host=socket.gethostname())
    assert "H100" in hardware["gpu"]
    print("RUN", hardware, flush=True)
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)

    def save(path, identity, completed, snapshots):
        trainer.atomic_torch(path, dict(identity=identity, completed=completed, snapshots=snapshots,
            model=model.state_dict(), optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(), np_rng=np.random.get_state(), python_rng=random.getstate()))

    def restore(path, identity):
        state = torch.load(path, map_location="cpu", weights_only=False)
        assert state["identity"] == identity, path
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["np_rng"])
        random.setstate(state["python_rng"])
        print("RESTORE", path, state["completed"], flush=True)
        return state["completed"], state["snapshots"]

    def step(a, b, lr, wd):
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
            raise RuntimeError(f"Nonfinite loss at row {b}")
        optimizer.step()
        model.zero_grad(set_to_none=True)
        return nll

    prefix_identity = dict(run_identity, stage="prefix")
    interrupted_prefix = OUT / "recovered_prefix_resume.pt"
    if not PREFIX.exists():
        if interrupted_prefix.exists():
            completed, snapshots = restore(interrupted_prefix, prefix_identity)
        else:
            completed, snapshots = restore(RECOVERED, original)
            assert completed == recovered["update"]
        assert not snapshots and recovered["update"] <= completed <= prefix_updates
        last_save = time.monotonic()
        for i in range(completed, prefix_updates):
            a, b = batches[i]
            factor = min(1., (i + 1) / warmup)
            nll = step(a, b, factor, factor)
            completed = i + 1
            if completed % 40 == 0 or completed == prefix_updates:
                print(f"PREFIX {completed}/{prefix_updates} epoch={targets_at(b)/U:.6f} train_nll={nll:.6f}", flush=True)
            if completed < prefix_updates and (stop or time.monotonic() - last_save >= 300):
                save(interrupted_prefix, prefix_identity, completed, [])
                last_save = time.monotonic()
                if stop:
                    raise SystemExit(75)
        save(PREFIX, prefix_identity, completed, [])
        print("PREFIX_READY", completed, start, PREFIX, flush=True)
    interrupted_prefix.unlink(missing_ok=True)
    prefix_sha256 = digest(PREFIX)

    for percent in PERCENTAGES:
        if stop:
            raise SystemExit(75)
        folder = OUT / f"wd_{percent:02d}"
        folder.mkdir(exist_ok=True)
        identity = dict(run_identity, prefix_sha256=prefix_sha256, percent=percent)
        complete = folder / "complete.json"
        checkpoint = folder / "resume.pt"
        if complete.exists():
            stored = read_json(complete)
            assert stored["identity"] == identity and [s["row"] for s in stored["snapshots"]] == ends
            checkpoint.unlink(missing_ok=True)
            continue
        completed, snapshots = (restore(checkpoint, identity) if checkpoint.exists() else
                                restore(PREFIX, prefix_identity))
        assert prefix_updates <= completed <= len(batches)
        assert [s["row"] for s in snapshots] == [end for end in ends if end <= batches[completed - 1][1]]
        for i in range(completed, len(batches)):
            a, b = batches[i]
            cycle = len(snapshots) + 1
            fraction = (b - (ends[cycle - 2] if cycle > 1 else start)) / E
            lr, wd = cycle_factors(fraction, percent)
            nll = step(a, b, lr, wd)
            if b == ends[cycle - 1]:
                path = folder / f"cycle_{cycle}_validation_logp.f32"
                val = trainer.evaluate(compiled, "val", microbatch, path)
                val["nll"] = float(-np.memmap(path, dtype=np.float32, mode="r").mean(dtype=np.float64))
                assert math.isfinite(val["nll"])
                snapshots.append(dict(cycle=cycle, row=b, update=i + 1, epoch=targets_at(b)/U, val=val))
                print(f"VALIDATION wd=+{percent}% cycle={cycle} NLL={val['nll']:.9f} train_nll={nll:.6f}", flush=True)
                save(checkpoint, identity, i + 1, snapshots)
            if stop and i + 1 < len(batches):
                if b != ends[cycle - 1]:
                    save(checkpoint, identity, i + 1, snapshots)
                raise SystemExit(75)
        assert [s["row"] for s in snapshots] == ends
        atomic_json(complete, dict(identity=identity, hardware=hardware, snapshots=snapshots))
        checkpoint.unlink(missing_ok=True)
        print("COMPLETE", percent, len(snapshots), flush=True)


def report():
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plan = read_json(PLAN)
    assert digest(ORIGINAL) == plan["original_sha256"]
    historical = read_json(ORIGINAL)["snapshots"][:CYCLES]
    assert [s["row"] for s in historical] == plan["cycle_ends"]
    results = {p: read_json(OUT / f"wd_{p:02d}" / "complete.json") for p in PERCENTAGES}
    prefix_sha256 = digest(PREFIX)
    recovery_sha256 = digest(RECOVERED)
    plan_sha256 = digest(PLAN)
    for p, result in results.items():
        assert result["identity"]["percent"] == p
        assert result["identity"]["plan_sha256"] == plan_sha256
        assert result["identity"]["original_precycle_sha256"] == recovery_sha256
        assert result["identity"]["prefix_sha256"] == prefix_sha256
        assert [s["row"] for s in result["snapshots"]] == plan["cycle_ends"]
        for snap in result["snapshots"]:
            val = snap["val"]
            path = Path(val["path"])
            assert path.stat().st_size == val["tokens"] * 4 and digest(path) == val["sha256"]
            assert -np.memmap(path, dtype=np.float32, mode="r").mean(dtype=np.float64) == val["nll"]
    rows = []
    for i, original in enumerate(historical):
        control, five, ten = (results[p]["snapshots"][i]["val"] for p in PERCENTAGES)
        assert control["tokens"] == five["tokens"] == ten["tokens"] == original["val"]["tokens"]
        rows.append(dict(cycle=i + 1, epoch=original["epoch"], validation_nll_wd_00=control["nll"],
                         validation_nll_wd_05=five["nll"], validation_nll_wd_10=ten["nll"],
                         delta_wd_05=five["nll"]-control["nll"], delta_wd_10=ten["nll"]-control["nll"],
                         original_validation_nll=original["val"]["nll"],
                         original_bitwise_match=control["sha256"] == original["val"]["sha256"]))
    write_csv(OUT / "curve.csv", rows)
    atomic_json(OUT / "summary.json", dict(rows=rows, prefix_sha256=prefix_sha256,
                recovered_checkpoint=dict(plan["recovered_checkpoint"], sha256=recovery_sha256),
                cycle_wd_start=plan["cycle_wd_start"], cycle_wd_peaks=plan["cycle_wd_peaks"],
                max_abs_replay_delta=max(abs(r["validation_nll_wd_00"] - r["original_validation_nll"]) for r in rows)))
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    x = [r["cycle"] for r in rows]
    for percent, color, marker in zip(PERCENTAGES, ("#34516c", "#c06b2c", "#177e76"), ("o", "s", "^"), strict=True):
        label = f"Peak WD +{percent}%" if percent else "Original peak WD"
        ax.plot(x, [r[f"validation_nll_wd_{percent:02d}"] for r in rows], label=label,
                color=color, marker=marker, lw=1.9, ms=5)
    ax.set(title="d9 seed 0 · 10 cycles from a common prefix checkpoint",
           xlabel="Cycle after prefix (1 epoch per cycle)", ylabel="Validation NLL", xticks=x)
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    fig.savefig(OUT / "curve.png", dpi=200)
    plt.close(fig)
    print("COMPLETE_REPORT", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("plan", "train", "report"))
    {"plan": freeze_plan, "train": train, "report": report}[parser.parse_args().command]()
