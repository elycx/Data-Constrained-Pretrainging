"""Offline FA3 binding and in-allocation checks. No kernel downloads or fallback."""
from functools import lru_cache
import importlib.metadata
import inspect
import math
from pathlib import Path
from time import perf_counter

import torch
from inputs import digest


@lru_cache(None)
def interface():
    import flash_attn_interface as fa
    import flash_attn_3_cuda as ext
    version = importlib.metadata.version('flash-attn')
    if not version.startswith('3.') or not {'causal', 'window_size'} <= set(inspect.signature(fa.flash_attn_func).parameters):
        raise RuntimeError('Install the matching Hopper FA3 extension before preflight')
    return fa, ext, version


def identity():
    fa, ext, version = interface()
    return dict(attention='FA3', flash_attn=version, interface_sha256=digest(Path(fa.__file__)),
                extension_sha256=digest(Path(ext.__file__)), autocast='bfloat16', dynamic=False)


# The site build is a pybind extension without a fake tensor implementation.
# Keep the external op opaque. The surrounding model uses static compilation.
@torch.compiler.disable
def attention(q, k, v, window_size):
    fa, _, _ = interface()
    if q.device.type != 'cuda' or window_size[1] != 0:
        raise ValueError('Expected CUDA and a causal window')
    # RMSNorm may promote Q and K to FP32 under autocast.
    result = fa.flash_attn_func(q.bfloat16(), k.bfloat16(), v.bfloat16(),
                                causal=True, window_size=window_size)
    out = result[0] if isinstance(result, tuple) else result
    if out.shape != q.shape or out.dtype != torch.bfloat16:
        raise RuntimeError('Unexpected FA3 output')
    return out


def compare_attention(fn, length, device):
    """Compare both windows against explicit masked FP32 attention incl. Q/K/V grads."""
    generator = torch.Generator(device=device).manual_seed(704)
    shape = (1, length, 2, 64)
    def sample():
        return torch.randn(shape, generator=generator, device=device, dtype=torch.bfloat16)
    inputs = [sample().requires_grad_(True) for _ in range(3)]
    grad = sample()
    idx = torch.arange(length, device=device)
    delta = idx[:, None] - idx[None, :]
    errors = {}
    for left in (length//2, length):
        out = fn(*inputs, (left, 0))
        actual = [out, *torch.autograd.grad(out, inputs, grad)]
        q, k, v = [x.detach().float().requires_grad_(True) for x in inputs]
        scores = (q.transpose(1,2) @ k.transpose(1,2).transpose(-2,-1)) / 8.
        scores.masked_fill_((delta < 0) | (delta > left), -torch.inf)
        ref = (scores.softmax(-1) @ v.transpose(1,2)).transpose(1,2)
        target = [ref, *torch.autograd.grad(ref, (q,k,v), grad.float())]
        for name, a, b in zip(('out','dq','dk','dv'), actual, target):
            err = float((a.float()-b).norm()/b.norm().clamp_min(1e-12))
            if not math.isfinite(err) or err > .03:
                raise RuntimeError(f'FA3 window={left} {name} relative L2 error {err}')
            errors[f'{left}_{name}'] = err
    return errors


def self_test(bundle, arrays, h, config, batch):
    """Warm the real compiled model and restore its complete untrained state."""
    from state import checkpoint
    model, opt, _, loader = bundle
    if opt.state or batch != config['device_batch'] or not model.training:
        raise RuntimeError('Run GPU checks before starting or restoring a trajectory')
    torch.cuda.reset_peak_memory_stats()
    errors = compare_attention(attention, h.L, 'cuda')
    snapshot = checkpoint(bundle)
    def sync_time():
        torch.cuda.synchronize()
        return perf_counter()
    losses = []
    started = sync_time()
    for step, a, b, _, _, beta, lr, wd, _ in h.schedule(config,4):
        for group in opt.param_groups:
            if group['kind'] == 'muon':
                group['momentum'] = beta
        losses.append(h.rt.train_step(*bundle,batch,a,b,lr,wd))
        h.confirm_steps(opt,step)
        if step == 1:
            warm = sync_time()
    end = sync_time()
    if not all(math.isfinite(x) for x in losses) or not all(
            bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise RuntimeError('Nonfinite GPU self-test')
    # Include the actual partial eval batches, never pad or discard eval rows.
    h.evaluate(bundle,arrays)
    eval_start = sync_time()
    h.evaluate(bundle,arrays)
    eval_seconds = sync_time()-eval_start
    peak = torch.cuda.max_memory_allocated()
    snapshot.seek(0)
    initial = torch.load(snapshot,map_location='cpu',weights_only=False)
    h.rt.restore(initial,model,opt)
    model.zero_grad(set_to_none=True)
    loader.epoch, loader.perm = -1, None
    if opt.state or not all(torch.equal(v.cpu(),initial['model'][k]) for k,v in model.state_dict().items()):
        raise RuntimeError('Initial state restore failed')
    if not torch.equal(initial['torch_rng'],torch.get_rng_state()) or not all(
            torch.equal(a,b) for a,b in zip(initial['cuda_rng'],torch.cuda.get_rng_state_all())):
        raise RuntimeError('RNG restore failed')
    return dict(gpu=torch.cuda.get_device_name(), depth=config['depth'], micro=batch,
                relative_l2=errors, losses=losses, first_step_s=warm-started,
                train_step_s=(end-warm)/3, eval_s=eval_seconds, peak_allocated_bytes=peak)
