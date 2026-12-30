"""Active H100 runtime extracted from the pinned training implementation."""
import hashlib, os, math, random, subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from grid import DEPTHS, MICRO
from training_recipe import BATCH, L, TOKENS
ROOT = Path(__file__).resolve().parents[1]
trainer = SimpleNamespace()
U_M = int(os.environ["LS_U"])

def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def check_sources(plan):
    for path, sha256 in plan["source_sha256"].items():
        assert digest(ROOT/path) == sha256, path
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    props = torch.cuda.get_device_properties(0)
    if props.major != 9 or props.total_memory < 75*(1024**3):
        raise RuntimeError('FA3 requires a Hopper GPU with at least 75 GiB')


def namespace(depth, epochs, batch):
    if batch != MICRO[depth] or BATCH % batch:
        raise ValueError(f"Unexpected microbatch for D{depth}: {batch}")
    source = (ROOT/"upstream/train.py").read_text().split("torch.backends.cuda.matmul.allow_tf32 = True")[0]
    start = source.index("parser = argparse.ArgumentParser")
    stop = source.index("# =============================================================================\n# Hyperparameters")
    # Do not fetch a kernel from the network. build() binds the checked local FA3.
    source = (source[:start] + source[stop:]).replace("_fa3 = _load_fa3()", "_fa3 = None")
    ns = dict(args=SimpleNamespace(U=U_M, d=depth, R=epochs, elr=None, wd=None, device_batch_size=batch),
              __name__="cim_upstream")
    exec(compile(source, str(ROOT/"upstream/train.py"), "exec"), ns)
    default = ns["default_device_batch_size"](depth)
    assert batch < default if depth in DEPTHS[10] else batch == default
    assert ns["device_batch_size"] == batch and ns["grad_accum_steps"] * batch == BATCH
    assert ns["SEQ_LEN"] == L and ns["TOKENS_PER_STEP"] == TOKENS
    return ns


def build(group, batch):
    from hopper import attention
    seed, depth = group["seed"], group["depth"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ns = namespace(depth, group["transfer_epochs"], batch)
    ns['flash_attn_func'] = attention
    with torch.device("meta"):
        uncompiled = ns["GPT"](ns["GPTConfig"](n_layer=depth, n_head=depth, n_embd=64*depth))
    uncompiled.to_empty(device="cuda")
    uncompiled.init_weights()
    uncompiled.ls10_microbatch = batch
    assert ns["num_params"](depth) == group["N"]
    assert uncompiled.num_params() == group["N"] + math.ceil(depth/2)*32*depth
    optimizer = uncompiled.setup_optimizer(group["lr_multiplier"], group["wd"])
    return uncompiled, optimizer, torch.compile(uncompiled, dynamic=False), trainer.Rows(seed)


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


def compress(values):
    shuffled = values.view(np.uint8).reshape(-1, 4).T.copy()
    return subprocess.run(["zstd", "-q", "-1", "-c"], input=shuffled.tobytes(), stdout=subprocess.PIPE,
                          check=True).stdout


def restore(state, model, optimizer):
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    np.random.set_state(state["np_rng"])
    random.setstate(state["python_rng"])
