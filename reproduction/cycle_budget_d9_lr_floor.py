"""Compare the original d9 cycle LR floor to a 2% floor for ten cycles."""
import argparse
import math
import random
import signal
import socket
from pathlib import Path
from statistics import mean

from cim_common import E, L, ROOT, U, atomic_json, digest, targets_at
from cycle_budget_d9_peak_wd import OUT as SOURCE, PREFIX, cycle_factors
from cycle_budget_followup import batches_for
from cycle_start_transfer import read_json, write_csv

OUT = SOURCE.with_name("lr_floor_probe")
PLAN = OUT / "plan.json"
REFERENCE = SOURCE / "wd_00/complete.json"
FLOOR = .02
ORIGINAL_FLOOR = .08
CYCLES = 10


def cycle_lr_wd(fraction):
    original_lr, wd = cycle_factors(fraction, 0)
    return original_lr - (ORIGINAL_FLOOR - FLOOR) * fraction, wd


def freeze_plan():
    previous = SOURCE / "plan.json"
    source = read_json(previous)
    control = read_json(REFERENCE)
    identity = control["identity"]
    assert identity["percent"] == 0 and identity["plan_sha256"] == digest(previous)
    assert identity["source_sha256"] == digest(Path(__file__).with_name("cycle_budget_d9_peak_wd.py"))
    assert identity["prefix_sha256"] == read_json(SOURCE / "summary.json")["prefix_sha256"]
    assert PREFIX.is_file()
    original = source["original"]
    spec = original["spec"]
    assert (spec["depth"], spec["seed"], spec["prefix_epochs"]) == (9, 0, 62.)
    ends = source["cycle_ends"]
    assert ends == [spec["prefix_rows"] + i * E for i in range(1, CYCLES + 1)]
    assert [s["row"] for s in control["snapshots"]] == ends
    plan = dict(original=original, prefix_path=str(PREFIX), prefix_sha256=identity["prefix_sha256"],
                prefix_identity={k: v for k, v in identity.items() if k not in {"percent", "prefix_sha256"}},
                prefix_updates=source["prefix_updates"], total_updates=source["total_updates"],
                cycle_ends=ends, reference_sha256=digest(REFERENCE), cycle_lr_floor=FLOOR,
                original_lr_floor=ORIGINAL_FLOOR, cycle_flops=(ends[-1]-spec["prefix_rows"]) * spec["row_flops"])
    if PLAN.exists():
        assert read_json(PLAN) == plan
    else:
        atomic_json(PLAN, plan)
    print("PLAN", plan["prefix_updates"], plan["total_updates"], plan["cycle_lr_floor"], plan["cycle_flops"], flush=True)


def train():
    plan = read_json(PLAN)
    assert plan["cycle_lr_floor"] == FLOOR and plan["original_lr_floor"] == ORIGINAL_FLOOR
    complete = OUT / "complete.json"
    if complete.exists():
        result = read_json(complete)
        receipt = read_json(OUT / "submission.json")
        legacy_sha256 = receipt["source_sha256"][str(Path(__file__).resolve().relative_to(ROOT))]
        assert result["identity"] == dict(plan_sha256=digest(PLAN), prefix_sha256=plan["prefix_sha256"],
                                          source_sha256=legacy_sha256, torch=plan["original"]["torch"])
        assert [s["row"] for s in result["snapshots"]] == plan["cycle_ends"]
        print("PRESERVE_COMPLETE", flush=True)
        return
    run_cycles(PLAN, OUT, cycle_lr_wd, f"floor={FLOOR:g}")


def run_cycles(plan_path, output, factors, label, schedule_sha256=None, initial=None):
    import numpy as np
    import torch
    from cim_high import cim_train as trainer

    plan = read_json(plan_path)
    original = plan["original"]
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert torch.__version__ == original["torch"]
    for path, sha256 in original["sha256"].items():
        assert digest(ROOT / path) == sha256, path
    prefix = Path(plan["prefix_path"])
    assert digest(prefix) == plan["prefix_sha256"]
    spec = original["spec"]
    start, ends = spec["prefix_rows"], plan["cycle_ends"]
    batches = batches_for(start, ends)
    first = plan["prefix_updates"]
    assert len(batches) == plan["total_updates"] and batches[first - 1][1] == batches[first][0] == start
    reference_ends = [(s["row"], s["update"]) for s in read_json(REFERENCE)["snapshots"]]
    planned_ends = [(b, i) for i, (_, b) in enumerate(batches, 1) if b in ends]
    assert planned_ends[:len(reference_ends)] == reference_ends[:len(planned_ends)]

    identity = dict(plan_sha256=digest(plan_path), prefix_sha256=plan["prefix_sha256"],
                    source_sha256=digest(Path(__file__)), torch=torch.__version__)
    if schedule_sha256 is not None:
        identity.update(schedule=label, schedule_sha256=schedule_sha256)
    hardware = dict(gpu=torch.cuda.get_device_name(), host=socket.gethostname())
    assert "H100" in hardware["gpu"]
    output.mkdir(parents=True, exist_ok=True)
    complete = output / "complete.json"
    checkpoint = output / "resume.pt"
    if complete.exists():
        result = read_json(complete)
        assert result["identity"] == identity and [s["row"] for s in result["snapshots"]] == ends
        print("PRESERVE_COMPLETE", flush=True)
        return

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

    if checkpoint.exists():
        path, expected_identity = checkpoint, identity
        expected_progress = None
    elif initial is not None:
        path = Path(initial["checkpoint"])
        manifest = Path(initial["manifest"])
        assert path.stat().st_size == initial["bytes"] and path.stat().st_ino == initial["inode"]
        assert digest(manifest) == initial["manifest_sha256"]
        previous = read_json(manifest)
        expected_identity = previous["identity"]
        assert expected_identity["prefix_sha256"] == plan["prefix_sha256"]
        expected_progress = (previous["snapshots"][-1]["update"], previous["snapshots"])
    else:
        path, expected_identity = prefix, dict(plan["prefix_identity"], stage="prefix")
        expected_progress = (first, [])
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["identity"] == expected_identity
    restored, snapshots = state["completed"], state["snapshots"]
    assert first <= restored <= len(batches)
    if expected_progress is not None:
        assert (restored, snapshots) == expected_progress
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    np.random.set_state(state["np_rng"])
    random.setstate(state["python_rng"])
    del state
    assert [s["row"] for s in snapshots] == [end for end in ends if end <= batches[restored - 1][1]]
    print("RESTORE", path, restored, hardware, flush=True)
    stop_requested = False

    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)

    def save(completed):
        trainer.atomic_torch(checkpoint, dict(identity=identity, completed=completed, snapshots=snapshots,
            model=model.state_dict(), optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(), np_rng=np.random.get_state(), python_rng=random.getstate()))

    for i in range(restored, len(batches)):
        a, b = batches[i]
        cycle = len(snapshots) + 1
        cycle_start = ends[cycle - 2] if cycle > 1 else start
        lr, wd = factors((b - cycle_start) / E)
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
        if b == ends[cycle - 1]:
            val_path = output / f"cycle_{cycle}_validation_logp.f32"
            val = trainer.evaluate(compiled, "val", microbatch, val_path)
            val["nll"] = float(-np.memmap(val_path, dtype=np.float32, mode="r").mean(dtype=np.float64))
            assert math.isfinite(val["nll"])
            snapshots.append(dict(cycle=cycle, row=b, update=i+1, epoch=targets_at(b)/U, val=val,
                                  train_nll=nll, lr_factor=lr, wd_factor=wd))
            print(f"VALIDATION {label} cycle={cycle} NLL={val['nll']:.9f} train_nll={nll:.6f}", flush=True)
            save(i + 1)
        if stop_requested and i + 1 < len(batches):
            if b != ends[cycle - 1]:
                save(i + 1)
            raise SystemExit(75)
    assert [s["row"] for s in snapshots] == ends
    atomic_json(complete, dict(identity=identity, hardware=hardware, snapshots=snapshots))
    print("COMPLETE", len(snapshots), flush=True)


def report():
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plan = read_json(PLAN)
    assert digest(REFERENCE) == plan["reference_sha256"]
    control, trial = (read_json(path) for path in (REFERENCE, OUT / "complete.json"))
    assert trial["identity"]["plan_sha256"] == digest(PLAN)
    assert control["identity"]["prefix_sha256"] == trial["identity"]["prefix_sha256"] == plan["prefix_sha256"]
    for run in (control, trial):
        assert [s["row"] for s in run["snapshots"]] == plan["cycle_ends"]
        for snap in run["snapshots"]:
            val = snap["val"]
            path = Path(val["path"])
            assert path.stat().st_size == val["tokens"] * 4 and digest(path) == val["sha256"]
            assert -np.memmap(path, dtype=np.float32, mode="r").mean(dtype=np.float64) == val["nll"]
    rows = []
    for a, b in zip(control["snapshots"], trial["snapshots"], strict=True):
        assert all(a[key] == b[key] for key in ("cycle", "epoch", "update", "row"))
        assert a["val"]["tokens"] == b["val"]["tokens"]
        assert math.isclose(b["lr_factor"], FLOOR) and math.isclose(b["wd_factor"], 1.)
        original_nll, new_nll = a["val"]["nll"], b["val"]["nll"]
        rows.append(dict(cycle=a["cycle"], epoch=a["epoch"], nll_floor_08=original_nll,
                         nll_floor_02=new_nll, delta_nll=new_nll - original_nll))
    write_csv(OUT / "curve.csv", rows)
    atomic_json(OUT / "summary.json", dict(rows=rows, control_hardware=control["hardware"],
                trial_hardware=trial["hardware"], mean_delta=mean(r["delta_nll"] for r in rows),
                prefix_sha256=plan["prefix_sha256"], cycle_flops=plan["cycle_flops"]))
    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    x = [r["cycle"] for r in rows]
    ax.plot(x, [r["nll_floor_08"] for r in rows], "-o", lw=1.9, ms=5, color="#34516c", label="Original LR floor (8%)")
    ax.plot(x, [r["nll_floor_02"] for r in rows], "-s", lw=1.9, ms=5, color="#177e76", label="Lower LR floor (2%)")
    ax.set(title="d9 seed 0 · Cycle learning-rate floor", xticks=x,
           xlabel="Cycle after prefix (1 epoch per cycle)", ylabel="Validation NLL")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    fig.savefig(OUT / "curve.png", dpi=200)
    plt.close(fig)
    print("COMPLETE_REPORT", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("plan", "train", "report"))
    {"plan": freeze_plan, "train": train, "report": report}[parser.parse_args().command]()
