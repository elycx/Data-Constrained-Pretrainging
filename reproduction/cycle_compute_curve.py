"""Sweep prefix compute and measure the second complete cycle's snapshot."""
import argparse
import json
import math
from pathlib import Path

from cim_common import DATA, E, L, PLAN, ROOT, U, atomic_json, digest, targets_at
from cycle_start_transfer import (
    BASELINE, BUDGET, DEPTH, N, R, REFERENCE, ROW_FLOPS, SEED, read_json, recipe, write_csv,
)

OUT = ROOT / "reproduction/outputs/u20_c5e17_cycle_compute_curve"
OFFSETS = (-10, -5, 0, 5, 10)
ORIGINAL, _ = recipe(REFERENCE)
ORIGINAL_ROWS = ORIGINAL["cycle_start_row"]
WARMUP = ORIGINAL["warmup_updates"]


def case_name(offset):
    return f"prefix_{offset:+d}"


def two_cycle_batches(start):
    ends = [start + E, start + 2 * E]
    batches = [(a, min(a + 240, end))
               for begin, end in zip([0, start, ends[0]], [start, *ends], strict=True)
               for a in range(begin, end, 240)]
    return ends, batches


def training_hparams(n, transfer_epochs):
    elr = 3.953e4 * U**-1.0141 * n**.2735 * transfer_epochs**.1199
    wd = 107.5 * U**-.8702 * n**.3978 * transfer_epochs**.6600
    return dict(elr=elr, wd=wd, lr_multiplier=elr / wd)


def configuration(offset):
    start = (ORIGINAL_ROWS * (100 + offset) + 50) // 100
    ends, batches = two_cycle_batches(start)
    prefix_epochs = targets_at(start) / U
    transfer_epochs = R if offset == 0 else 2 * prefix_epochs
    return dict(offset_pct=offset, U=U, N=N, M=1, depth=DEPTH, seed=SEED,
                reference_budget=BUDGET, prefix_flops=start * ROW_FLOPS,
                actual_train_flops=ends[-1] * ROW_FLOPS, prefix_rows=start, prefix_epochs=prefix_epochs,
                transfer_epochs=transfer_epochs, cycle_ends=ends, second_epoch=targets_at(ends[-1]) / U,
                updates=len(batches), warmup_updates=WARMUP, **training_hparams(N, transfer_epochs)), batches


def freeze_plan():
    original_path = BASELINE / "complete.json"
    original = read_json(original_path)
    spec, _ = configuration(0)
    old = original["identity"]["common"]
    assert old["recipe"]["prefix_rows"] == ORIGINAL_ROWS
    assert old["recipe"]["N"] == N and old["recipe"]["seed"] == SEED
    assert old["recipe"]["warmup_updates"] == WARMUP
    assert old["recipe"]["training_flops"] == ORIGINAL["actual_train_flops"]
    assert original["identity"]["cycle_peak"] == 1.
    assert [snap["row"] for snap in original["snapshots"][:2]] == spec["cycle_ends"]
    for path in ("reproduction/cim_common.py", "reproduction/cim_train.py",
                 "upstream/train.py", str((PLAN / "models.csv").relative_to(ROOT))):
        assert digest(ROOT / path) == old["sha256"][path], path
    data = read_json(DATA.parent / "data_manifest.json")
    assert data == old["data"]
    for split, meta in data.items():
        path = DATA / f"{split}.bin"
        assert path.stat().st_size == 2 * meta["tokens"] and digest(path) == meta["sha256"]
    cases = []
    for offset in OFFSETS:
        spec, batches = configuration(offset)
        assert batches[0][0] == 0 and batches[-1][1] == spec["cycle_ends"][-1]
        assert all(b == a_next for (_, b), (a_next, _) in zip(batches, batches[1:]))
        assert WARMUP < next(i for i, (_, b) in enumerate(batches, 1) if b == spec["prefix_rows"])
        assert spec["actual_train_flops"] < BUDGET
        cases.append(spec)
        print(dict(offset=offset, prefix_flops=spec["prefix_flops"], prefix_epochs=spec["prefix_epochs"],
                   second_epoch=spec["second_epoch"], lr=spec["lr_multiplier"], wd=spec["wd"]), flush=True)
    atomic_json(OUT / "plan.json", dict(cases=cases, data=data,
                evaluation="Validation NLL of the second complete one-epoch cycle",
                baseline_training_sha256=digest(original_path),
                reused_baseline_snapshot=original["snapshots"][1]))


def train(offset):
    assert offset != 0
    spec, batches = configuration(offset)
    plan = read_json(OUT / "plan.json")
    assert spec in plan["cases"]
    folder = OUT / case_name(offset)
    complete = folder / "complete.json"
    if complete.exists():
        old = read_json(complete)
        assert old["identity"]["spec"] == spec and old["identity"]["data"] == plan["data"]
        assert old["updates"] == spec["updates"]
        assert [snap["row"] for snap in old["snapshots"]] == spec["cycle_ends"]
        print("PRESERVE_COMPLETE", offset, flush=True)
        return

    import cim_train

    train_cycles(spec, batches, folder, plan["data"], f"{offset:+}%", cim_train, R,
                 (ROOT / "reproduction/cycle_start_transfer.py",))


def train_cycles(spec, batches, folder, data, label, trainer, reference_epochs, experiment_sources,
                 *, calibration=False, initial=None, score_partial_cycle=True):
    import random
    import signal
    import time

    import numpy as np
    import torch

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    folder.mkdir(parents=True, exist_ok=True)
    files = (Path(__file__), Path(trainer.__file__), ROOT / "upstream/train.py",
             ROOT / "reproduction/cim_common.py", *experiment_sources)
    identity = dict(spec=spec, data=data, torch=torch.__version__, attention="SDPA",
                    sha256={str(path.resolve().relative_to(ROOT)): digest(path) for path in files})
    if calibration:
        identity["calibration"] = True
    complete = folder / "complete.json"
    if complete.exists():
        assert read_json(complete)["identity"] == identity
        print("PRESERVE_COMPLETE", label, flush=True)
        return

    seed, depth = spec["seed"], spec["depth"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ns = trainer.upstream(depth, reference_epochs)
    config = ns["GPTConfig"](n_layer=depth, n_head=depth, n_embd=64 * depth)
    with torch.device("meta"):
        model = ns["GPT"](config)
    model.to_empty(device="cuda")
    model.init_weights()
    optimizer = model.setup_optimizer(spec["lr_multiplier"], spec["wd"])
    loader = trainer.Rows(seed)
    microbatch = ns["device_batch_size"]

    checkpoint = folder / "resume.pt"
    completed, snapshots, elapsed = 0, [], 0.
    if checkpoint.exists() or initial:
        starting = not checkpoint.exists()
        state = torch.load(initial[0] if starting else checkpoint, map_location="cpu", weights_only=False)
        if starting:
            source, first_calibration = initial[1:]
            assert state["identity"] == source["identity"] and state["completed"] == source["updates"]
            assert state["snapshots"] == source["snapshots"] and len(state["snapshots"]) == 2
            if first_calibration is not None:
                state["snapshots"][0]["calib"] = first_calibration
        else:
            assert state["identity"] == identity
        completed, snapshots, elapsed = (state[key] for key in ("completed", "snapshots", "elapsed"))
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["np_rng"])
        random.setstate(state["python_rng"])
        del state
        print("RESTORED", label, completed, flush=True)
    compiled = torch.compile(model, dynamic=True)
    started = last_save = time.monotonic()
    stop_requested = False

    def request_stop(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)

    def save():
        trainer.atomic_torch(checkpoint, dict(
            identity=identity, completed=completed, snapshots=snapshots,
            elapsed=elapsed + time.monotonic() - started, model=model.state_dict(),
            optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(), np_rng=np.random.get_state(),
            python_rng=random.getstate()))

    def evaluate(split, cycle):
        split_name = "validation" if split == "val" else split
        path = folder / f"cycle_{cycle}_{split_name}_logp.f32"
        meta = trainer.evaluate(compiled, split, microbatch, path)
        meta["nll"] = float(-np.memmap(path, dtype=np.float32, mode="r").mean(dtype=np.float64))
        assert math.isfinite(meta["nll"])
        return meta

    start, ends = spec["prefix_rows"], spec["cycle_ends"]
    snapshot_ends = (ends if score_partial_cycle else
                     [end for begin, end in zip([start, *ends[:-1]], ends, strict=True) if end - begin == E])
    warmup = spec["warmup_updates"]
    saved_row = batches[completed - 1][1] if completed else 0
    assert [s["row"] for s in snapshots] == [end for end in snapshot_ends if end <= saved_row]
    if initial and calibration and len(snapshots) == 2 and "calib" not in snapshots[-1]:
        assert completed == snapshots[-1]["update"]
        snapshots[-1]["calib"] = evaluate("calib", 2)
        save()
    print(json.dumps(dict(spec=spec, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                          microbatch=microbatch)), flush=True)
    for i in range(completed, len(batches)):
        a, b = batches[i]
        if i < warmup:
            lr = wd = (i + 1) / warmup
        elif b <= start:
            lr = wd = 1.
        else:
            cycle_index = len(snapshots)
            cycle_start = ends[cycle_index - 1] if cycle_index else start
            length = ends[cycle_index] - cycle_start if score_partial_cycle else E
            fraction = (b - cycle_start) / length
            lr, wd = 1. - .92 * fraction, .7 + .3 * fraction
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr
            group["weight_decay"] = group["initial_wd"] * wd
        ids = loader.ids(a, b - a)
        tokens = sum(min(L, U - row * L) for row in ids)
        assert tokens == targets_at(b) - targets_at(a)
        nll = 0.
        for offset_in_batch in range(0, len(ids), microbatch):
            x, y = loader.get(ids[offset_in_batch:offset_in_batch + microbatch])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = compiled(x, y, reduction="none").sum() / tokens
            loss.backward()
            nll += float(loss.detach())
        if not math.isfinite(nll):
            raise RuntimeError(f"Nonfinite training NLL at update {i + 1}")
        optimizer.step()
        model.zero_grad(set_to_none=True)
        completed = i + 1
        if completed % 40 == 0 or b in ends or b == start:
            print(f"PROGRESS {label} {completed}/{len(batches)} epoch={targets_at(b) / U:.6f} "
                  f"train_nll={nll:.6f}", flush=True)
        if b in snapshot_ends:
            cycle = len(snapshots) + 1
            snap = dict(cycle=cycle, row=b, update=completed, epoch=targets_at(b) / U)
            if calibration:
                snap["calib"] = evaluate("calib", cycle)
            snap["val"] = evaluate("val", cycle)
            snapshots.append(snap)
            print(f"VALIDATION {label} cycle={cycle} NLL={snap['val']['nll']:.9f}", flush=True)
            save()
            last_save = time.monotonic()
        if time.monotonic() - last_save >= 300:
            save()
            last_save = time.monotonic()
        if stop_requested and completed < len(batches):
            save()
            raise SystemExit(75)
    assert [snap["row"] for snap in snapshots] == snapshot_ends
    if snapshot_ends[-1] != ends[-1]:
        save()
    atomic_json(complete, dict(identity=identity, updates=completed, snapshots=snapshots,
                               elapsed_seconds=elapsed + time.monotonic() - started))
    print("COMPLETE_TRAIN", label, completed, flush=True)


def report():
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plan = read_json(OUT / "plan.json")
    original_path = BASELINE / "complete.json"
    assert digest(original_path) == plan["baseline_training_sha256"]
    reference = plan["reused_baseline_snapshot"]["val"]

    def checked_logp(meta):
        path = Path(meta["path"])
        assert path.stat().st_size == 4 * meta["tokens"] and digest(path) == meta["sha256"]
        array = np.memmap(path, dtype=np.float32, mode="r")
        assert abs(-array.mean(dtype=np.float64) - meta["nll"]) < 1e-9
        return array

    ref = checked_logp(reference)
    starts = np.arange(0, len(ref), 32768)
    counts = np.diff(np.r_[starts, len(ref)])
    draws = np.random.default_rng(0).integers(0, len(counts), size=(2000, len(counts)))
    sampled_count = counts[draws].sum(axis=1)
    results = []
    for spec in plan["cases"]:
        offset = spec["offset_pct"]
        if offset == 0:
            snapshot = plan["reused_baseline_snapshot"]
        else:
            trained = read_json(OUT / case_name(offset) / "complete.json")
            assert trained["identity"]["spec"] == spec and trained["updates"] == spec["updates"]
            assert [snap["row"] for snap in trained["snapshots"]] == spec["cycle_ends"]
            snapshot = trained["snapshots"][1]
        observed = checked_logp(snapshot["val"])
        assert len(observed) == len(ref) and snapshot["epoch"] == spec["second_epoch"]
        diffs = np.add.reduceat(ref.astype(np.float64) - observed, starts)
        delta = float(diffs.sum() / len(ref))
        nll = snapshot["val"]["nll"]
        assert abs(delta - (nll - reference["nll"])) < 1e-9
        low, high = np.quantile(diffs[draws].sum(axis=1) / sampled_count, [.025, .975])
        results.append(dict(offset_pct=offset, prefix_flops=spec["prefix_flops"],
                            prefix_epochs=spec["prefix_epochs"], snapshot_epoch=snapshot["epoch"],
                            actual_train_flops=spec["actual_train_flops"], transfer_epochs=spec["transfer_epochs"],
                            lr_multiplier=spec["lr_multiplier"], wd=spec["wd"], validation_nll=nll,
                            delta_vs_original=delta, delta_ci95_low=float(low), delta_ci95_high=float(high),
                            reused_original=offset == 0))
    write_csv(OUT / "curve.csv", results)
    atomic_json(OUT / "summary.json", dict(points=results,
                bootstrap="2,000 paired draws of 32,768-token validation blocks, conditional on seed 0"))

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#152d40"}):
        fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
        x = [p["prefix_flops"] / 1e17 for p in results]
        y = [p["validation_nll"] for p in results]
        ax.plot(x, y, "-o", color="#127f80", linewidth=2, markersize=6, zorder=3)
        ax.scatter(x[2], y[2], s=76, facecolor="white", edgecolor="#127f80", linewidth=2, zorder=4)
        for xx, yy in zip(x, y, strict=True):
            ax.annotate(f"{yy:.5f}", (xx, yy), xytext=(0, 11), textcoords="offset points",
                        ha="center", color="#152d40", fontsize=10,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax.set_title("Validation NLL after two cycles", loc="left", fontsize=17, fontweight="bold", pad=29)
        ax.text(0, 1.023, "20M unique tokens   ·   50.9M parameters   ·   Seed 0",
                transform=ax.transAxes, color="#536475")
        ax.set(xlabel=r"Compute before cycles, $C'$ ($10^{17}$ FLOPs)",
               ylabel="Validation NLL (nats)",
               xticks=x, xticklabels=[f"{xx:.3f}\n{p['offset_pct']:+d}%" for xx, p in zip(x, results, strict=True)])
        ax.margins(x=.10, y=.22)
        ax.grid(axis="y", color="#d9e3e8", linewidth=.8)
        ax.set_axisbelow(True)
        for extension in ("png", "pdf"):
            fig.savefig(OUT / f"curve.{extension}", dpi=200, facecolor="white")
        plt.close(fig)
    print("COMPLETE_REPORT", len(results), "points", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("plan", "train", "report"))
    parser.add_argument("offset", choices=OFFSETS, nargs="?", type=int)
    args = parser.parse_args()
    if args.command == "plan":
        freeze_plan()
    elif args.command == "train":
        train(args.offset)
    else:
        report()
