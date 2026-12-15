"""Single-GPU prefix and cycle training with resumable lossless prediction packs."""
import argparse
import gc
import hashlib
import math
import os
import random
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from cim_common import E, L, ROOT, U, atomic_json, digest, targets_at
from cim_high import cim_train as trainer
from cycle_budget_followup import batches_for
from cycle_start_transfer import read_json
from .plan import DEPTHS, GATE, OUT, PEAKS, PLAN, TARGETS, rates

SPLITS = ("calib", "val")
SAVE_SECONDS = 600
STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def check_sources(plan):
    for path, sha256 in plan["source_sha256"].items():
        assert digest(ROOT/path) == sha256, path
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    assert "H100" in torch.cuda.get_device_name()


def namespace(depth, epochs, batch):
    if depth < 12 and batch == 40:
        return trainer.upstream(depth, epochs)
    source = (ROOT/"upstream/train.py").read_text().split("torch.backends.cuda.matmul.allow_tf32 = True")[0]
    start = source.index("parser = argparse.ArgumentParser")
    stop = source.index("# =============================================================================\n# Hyperparameters")
    source = (source[:start] + source[stop:]).replace("_fa3 = _load_fa3()", "_fa3 = None")
    ns = dict(args=SimpleNamespace(U=20, d=depth, R=epochs, elr=None, wd=None, device_batch_size=batch),
              __name__="cim_upstream")
    exec(compile(source, str(ROOT/"upstream/train.py"), "exec"), ns)
    return ns


def build(group, batch):
    seed, depth = group["seed"], group["depth"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ns = namespace(depth, group["transfer_epochs"], batch)
    assert ns["device_batch_size"] == batch and 240 % batch == 0
    with torch.device("meta"):
        uncompiled = ns["GPT"](ns["GPTConfig"](n_layer=depth, n_head=depth, n_embd=64*depth))
    uncompiled.to_empty(device="cuda")
    uncompiled.init_weights()
    assert ns["num_params"](depth) == group["N"]
    assert uncompiled.num_params() == group["N"] + math.ceil(depth/2)*32*depth
    optimizer = uncompiled.setup_optimizer(group["lr_multiplier"], group["wd"])
    return uncompiled, optimizer, torch.compile(uncompiled, dynamic=True), trainer.Rows(seed)


def train_step(model, optimizer, compiled, loader, batch, begin, end, lr, wd):
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lr
        group["weight_decay"] = group["initial_wd"] * wd
    ids = loader.ids(begin, end-begin)
    tokens = sum(min(L, U-row*L) for row in ids)
    assert tokens == targets_at(end)-targets_at(begin)
    nll = 0.
    for offset in range(0, len(ids), batch):
        x, y = loader.get(ids[offset:offset+batch])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = compiled(x, y, reduction="none").sum()/tokens
        loss.backward()
        nll += float(loss.detach())
    if not math.isfinite(nll):
        raise RuntimeError(f"Nonfinite training NLL at row {end}")
    optimizer.step()
    model.zero_grad(set_to_none=True)
    return nll


def pack_path(folder, split):
    return folder / f"{split}.f32.zst"


def compress(values):
    shuffled = values.view(np.uint8).reshape(-1, 4).T.copy()
    return subprocess.run(["zstd", "-q", "-1", "-c"], input=shuffled.tobytes(), stdout=subprocess.PIPE,
                          check=True).stdout


def read_snapshot(folder, split, snapshot):
    meta = snapshot[split]
    with pack_path(folder, split).open("rb") as handle:
        handle.seek(meta["offset"])
        frame = handle.read(meta["bytes"])
    assert len(frame) == meta["bytes"]
    shuffled = subprocess.run(["zstd", "-q", "-d", "-c"], input=frame, stdout=subprocess.PIPE,
                             check=True).stdout
    values = np.frombuffer(shuffled, dtype=np.uint8).reshape(4, -1).T.copy().view(np.float32).reshape(-1)
    assert len(values) == meta["tokens"] and hashlib.sha256(values).hexdigest() == meta["sha256"]
    return values


def evaluation(compiled, batch, folder, scratch, split):
    raw = scratch / f"{split}.f32"
    meta = trainer.evaluate(compiled, split, batch, raw)
    values = np.memmap(raw, mode="r", dtype=np.float32)
    nll = float(-values.mean(dtype=np.float64))
    assert math.isfinite(nll)
    archive = compress(values)
    del values
    raw.unlink()
    with pack_path(folder, split).open("ab") as stream:
        offset = stream.tell()
        stream.write(archive)
    return dict(nll=nll, offset=offset, bytes=len(archive), tokens=meta["tokens"], sha256=meta["sha256"])


def gate():
    plan = read_json(PLAN)
    check_sources(plan)
    if GATE.exists():
        assert read_json(GATE)["plan_sha256"] == digest(PLAN)
        return
    results = {}
    for depth in DEPTHS:
        group = next(g for g in plan["groups"] if g["depth"] == depth)
        if depth >= 14:
            microbatches = (24, 20, 16)
        elif depth >= 12:
            microbatches = (30, 24, 20)
        else:
            microbatches = (40, 30, 24)
        for batch in microbatches:
            try:
                with tempfile.TemporaryDirectory(prefix="cycle-grid-gate-", dir=os.getenv("SLURM_TMPDIR")) as local:
                    scratch = Path(local)
                    torch.cuda.reset_peak_memory_stats()
                    m, opt, compiled, loader = build(group, batch)
                    train_step(m, opt, compiled, loader, batch, 0, 240, 1., 1.)
                    start = time.monotonic()
                    for i in (1, 2, 3):
                        train_step(m, opt, compiled, loader, batch, 240*i, 240*(i+1), 1., 1.)
                    torch.cuda.synchronize()
                    step_seconds = (time.monotonic()-start)/3
                    evaluation(compiled, batch, scratch, scratch, "calib")
                    start = time.monotonic()
                    snapshot = {s:evaluation(compiled, batch, scratch, scratch, s) for s in SPLITS}
                    eval_seconds = time.monotonic()-start
                    for split in SPLITS:
                        logp = read_snapshot(scratch, split, snapshot)
                        assert -logp.mean(dtype=np.float64) == snapshot[split]["nll"]
                    checkpoint = scratch/"state.pt"
                    torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict()),checkpoint)
                    results[str(depth)] = dict(batch=batch, step_seconds=step_seconds, eval_seconds=eval_seconds,
                        packed_bytes=sum(x["bytes"] for x in snapshot.values()),
                        raw_bytes=sum(4*x["tokens"] for x in snapshot.values()),
                        checkpoint_bytes=checkpoint.stat().st_size, peak_vram=torch.cuda.max_memory_reserved())
                    print("GATE_DEPTH",depth,results[str(depth)],flush=True)
                break
            except torch.cuda.OutOfMemoryError:
                print("GATE_OOM",depth,batch,flush=True)
                if batch == microbatches[-1]:
                    raise
            finally:
                m=opt=compiled=loader=None
                gc.collect()
                torch.cuda.empty_cache()
    for group in plan["groups"]:
        if reuse := group.get("reuse_prefix"):
            cached = torch.load(reuse["path"], mmap=True, map_location="meta", weights_only=False)
            assert cached["identity"] == reuse["identity"] and cached["completed"] == reuse["completed"]
    atomic_json(GATE,dict(plan_sha256=digest(PLAN),gpu=torch.cuda.get_device_name(), torch=torch.__version__, depths=results))


def restart_pointer(folder):
    path = folder / "work" / "restart.json"
    return read_json(path) if path.exists() else None


def save_state(folder, model, optimizer, identity, update, row, snapshots):
    state_dir = folder / "work"
    state_dir.mkdir(exist_ok=True)
    old = restart_pointer(folder)
    slot = 1-old["slot"] if old else 0
    blob = dict(identity=identity,completed=update,snapshots=snapshots,model=model.state_dict(),optimizer=optimizer.state_dict(),
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                np_rng=np.random.get_state(),python_rng=random.getstate())
    with (state_dir / f"restart_{slot}.pt").open("wb") as handle:
        torch.save(blob,handle)
    atomic_json(state_dir/"restart.json",dict(slot=slot,update=update,row=row,snapshots=len(snapshots)))
    print("CHECKPOINT",folder.name,update,row,len(snapshots),flush=True)


def saved_state(folder):
    pointer = restart_pointer(folder)
    state = torch.load(folder/"work"/f'restart_{pointer["slot"]}.pt',map_location="cpu",weights_only=False)
    assert state["completed"] == pointer["update"] and len(state["snapshots"]) == pointer["snapshots"]
    return state


def restore(state, model, optimizer):
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    np.random.set_state(state["np_rng"])
    random.setstate(state["python_rng"])


def trim_pack(folder, snapshots):
    for split in SPLITS:
        expected = snapshots[-1][split]["offset"]+snapshots[-1][split]["bytes"] if snapshots else 0
        path = pack_path(folder,split)
        if path.exists():
            assert path.stat().st_size >= expected
            with path.open("r+b") as handle:
                handle.truncate(expected)
        else:
            assert expected == 0


def release_scratch(folder):
    # Truncate temporary blobs before unlinking so the filesystem trash retains no payload.
    paths = [pack_path(folder,s) for s in SPLITS] + list((folder/"work").glob("restart_*.pt"))
    for path in paths:
        if path.exists():
            with path.open("r+b") as handle:
                handle.truncate(0)
            path.unlink()
    (folder/"work"/"restart.json").unlink(missing_ok=True)


def train_stage(group, folder, batch, identity, batches, begin, peak, prefix_source):
    folder.mkdir(parents=True,exist_ok=True)
    done = folder/"complete.json"
    if done.exists():
        result = read_json(done)
        assert result["identity"] == identity and result["updates"] == len(batches)
        return result
    model, opt, compiled, loader = build(group,batch)
    completed, snapshots = begin, []
    if restart_pointer(folder):
        state = saved_state(folder)
        assert state["identity"] == identity
        completed, snapshots = state["completed"],state["snapshots"]
        restore(state,model,opt)
        del state
    elif prefix_source is not None:
        if isinstance(prefix_source, dict):
            path = Path(prefix_source["path"])
            assert path.stat().st_size == prefix_source["size"]
            with path.open("rb") as stream:
                assert hashlib.file_digest(stream,"sha256").hexdigest() == prefix_source["sha256"]
            state = torch.load(path,map_location="cpu",weights_only=False)
            assert state["identity"] == prefix_source["identity"]
        else:
            state = saved_state(prefix_source)
        assert state["completed"] == begin and not state["snapshots"]
        restore(state,model,opt)
        del state
    assert begin <= completed <= len(batches)
    if peak is not None:
        trim_pack(folder,snapshots)
        assert len(snapshots) == (batches[completed-1][1]-group["prefix_rows"])//E
    print("START",group["name"],folder.name,completed,len(batches),flush=True)
    last_save = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="d9d12-eval-",dir=os.getenv("SLURM_TMPDIR")) as local:
        scratch = Path(local)
        for i in range(completed,len(batches)):
            a,b = batches[i]
            lr,wd = rates(group,i+1,b,peak or 100)
            nll = train_step(model,opt,compiled,loader,batch,a,b,lr,wd)
            update = i+1
            cycle_row = b-group["prefix_rows"]
            if peak is not None and cycle_row % E == 0:
                snap = dict(cycle=cycle_row//E,row=b,epoch=targets_at(b)/U,update=update,train_nll=nll)
                snap.update({s:evaluation(compiled,batch,folder,scratch,s) for s in SPLITS})
                snapshots.append(snap)
                atomic_json(folder/"progress.json",dict(update=update,cycle=snap["cycle"],validation_nll=snap["val"]["nll"]))
                print("VALIDATION",group["name"],peak,snap["cycle"],snap["val"]["nll"],flush=True)
            elif update % 80 == 0:
                print("PROGRESS",group["name"],folder.name,update,len(batches),nll,flush=True)
            if STOP or update == len(batches) or time.monotonic()-last_save>=SAVE_SECONDS:
                save_state(folder,model,opt,identity,update,b,snapshots)
                last_save = time.monotonic()
            if STOP and update < len(batches):
                raise SystemExit(75)
    assert restart_pointer(folder)["update"] == len(batches)
    result = dict(identity=identity,snapshots=snapshots,updates=len(batches),gpu=torch.cuda.get_device_name())
    atomic_json(done,result)
    previous_slot = 1-restart_pointer(folder)["slot"]
    previous = folder/"work"/f"restart_{previous_slot}.pt"
    if previous.exists():
        with previous.open("r+b") as handle:
            handle.truncate(0)
        previous.unlink()
    return result


def run_group(index):
    from .score import score

    plan = read_json(PLAN)
    gate_report = read_json(GATE)
    assert gate_report["plan_sha256"] == digest(PLAN) and gate_report["torch"] == torch.__version__
    check_sources(plan)
    signal.signal(signal.SIGTERM,request_stop)
    group = plan["groups"][index]
    directory = OUT/group["name"]
    if (directory/"complete.json").exists():
        return
    directory.mkdir(exist_ok=True)
    batch = gate_report["depths"][str(group["depth"])]["batch"]
    start,q = group["prefix_rows"],group["budgets"][-1]["rows"]
    ends = [*range(start+E,q,E),q]
    batches = batches_for(start,ends)
    first = next(i for i,(_,b) in enumerate(batches,1) if b==start)
    base_identity = dict(plan_sha256=digest(PLAN),runtime_sha256=digest(Path(__file__)),
                         group=group["name"],batch=batch,torch=torch.__version__)
    prefix = group.get("reuse_prefix",directory/"prefix")
    if any(not (directory/f"peak_{peak}"/"scores.json").exists() for peak in PEAKS) and isinstance(prefix,Path):
        train_stage(group,prefix,batch,dict(base_identity,stage="prefix"),batches[:first],0,None,None)
    if isinstance(prefix,dict):
        assert batch==40 and first==prefix["completed"]
    for peak in PEAKS:
        if STOP:
            raise SystemExit(75)
        folder = directory/f"peak_{peak}"
        if not (folder/"scores.json").exists():
            done = train_stage(group,folder,batch,dict(base_identity,stage="cycle",peak=peak),batches,first,peak,prefix)
            assert [s["row"] for s in done["snapshots"]] == list(range(start+E,q+1,E))
            gc.collect()
            torch.cuda.empty_cache()
            if STOP:
                raise SystemExit(75)
            score(group,peak,folder,done,plan,read_snapshot,lambda:STOP)
        assert len(read_json(folder/"scores.json")["scores"]) == len(group["budgets"])*len(plan["inference_budgets"])
        release_scratch(folder)
    if isinstance(prefix,Path):
        release_scratch(prefix)
    atomic_json(directory/"complete.json",dict(identity=base_identity,peaks=list(PEAKS)))
    print("COMPLETE_GROUP",group["name"],flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest="mode",required=True)
    commands.add_parser("gate")
    commands.add_parser("group").add_argument("index",type=int,choices=range(len(DEPTHS)*len(TARGETS)))
    args=parser.parse_args()
    if args.mode=="gate":
        gate()
    else:
        run_group(args.index)
