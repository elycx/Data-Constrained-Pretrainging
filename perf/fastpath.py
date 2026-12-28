"""Opt-in LS10 performance candidate. No scheduling or recipe changes."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import stat
import subprocess
import sys

import numpy as np
import torch


def ordered_loss(parts):
    # One host transfer. Never reduce on the GPU or with sum() (compensated
    # summation on some Python versions differs from repeated +=).
    total = 0.
    for scalar in torch.stack(parts).cpu().tolist():
        total += scalar
    return total


def device_rows(loader, start, ids, device):
    # FullBatchRows.ids still owns randperm and the generator. A restore clears
    # loader.perm, so the next call will also refresh the device copy.
    perm = loader.perm
    offset = start % loader.rows
    if perm is None or perm[offset:offset+len(ids)] != ids:
        raise RuntimeError("Unexpected training permutation")
    if getattr(loader, '_perm_source', None) is not perm:
        loader._device_indices = torch.tensor(perm, dtype=torch.long, device=device)
        loader._perm_source = perm
    return loader._device_indices[offset:offset+len(ids)]


def mask(length, window, device):
    i = torch.arange(length, device=device)
    return (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] <= window)


def cache_masks(model):
    # runtime.namespace gives each model its own executed upstream namespace.
    ns = model.forward.__globals__
    if ns['_fa3'] is not None:
        raise RuntimeError('Only the SDPA path is supported')
    length = model.config.sequence_len
    device = next(model.parameters()).device
    masks = {w: mask(length, w, device) for w in {x[0] for x in model.window_sizes}}
    original = ns['flash_attn_func']

    def attention(q, k, v, window_size):
        if q.size(1) != length or q.device != device or window_size[0] not in masks:
            return original(q, k, v, window_size)
        y = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=masks[window_size[0]])
        return y.transpose(1, 2)
    ns['flash_attn_func'] = attention
    return masks


class Writer:
    """One CPU writer, one outstanding snapshot. Only the producer touches CUDA."""
    def __init__(self, store, report):
        self.store = store
        self.report = report
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='ls10-save')
        self.pending = None

    def __enter__(self):
        return self

    def _write(self, rec, meta):
        for name, x in rec.items():
            meta[name] = dict(sha256=sha256(x).hexdigest(),
                              nll=-float(x.mean(dtype=np.float64)), tokens=x.size)
        self.store(rec, meta)
        return meta

    def submit(self, rec, meta):
        self.flush()
        # evaluate() returns newly allocated host arrays, never reused by CUDA.
        for arr in rec.values():
            arr.flags.writeable = False
        self.pending = self.executor.submit(self._write, rec, meta)
        return rec

    def flush(self):
        if self.pending is not None:
            work, self.pending = self.pending, None
            self.report(work.result())  # rethrow a failed write or failed read-back

    def __exit__(self, *exc):
        try:
            self.flush()
        finally:
            self.executor.shutdown(wait=True)


def signature(path):
    s = path.lstat()
    if not stat.S_ISREG(s.st_mode):
        raise ValueError(f'Unexpected checkpoint or prediction file: {path}')
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


class ForkCache:
    """Process-local, byte-bounded LRU. Disk remains authoritative across restarts."""
    def __init__(self, limit=8 << 30):
        self.limit = limit
        self.entries = OrderedDict()
        self.size = self.hits = self.misses = 0

    def forget(self, path):
        old = self.entries.pop(path, None)
        if old is not None:
            self.size -= old[0]

    def remember(self, path, content, bank, snaps):
        self.forget(path)
        total = content.getbuffer().nbytes + sum(a.nbytes for r in bank for a in r.values())
        if total > self.limit:
            return
        while self.size + total > self.limit:
            self.forget(next(iter(self.entries)))
        # Shallow copies share immutable CPU arrays already held at this fork.
        stamps = {Path(info['prediction']): signature(Path(info['prediction']))
                  for snap in snaps for info in (snap['val'], snap['calib'])}
        self.entries[path] = (total, signature(path), stamps, content, tuple(bank))
        self.size += total

    def lookup(self, path, meta):
        item = self.entries.get(path)
        if item is not None:
            _, stamp, stamps, content, bank = item
            if signature(path) == stamp and all(signature(p) == v for p,v in stamps.items()):
                view = content.getbuffer()
                try:
                    if len(view) != meta['length'] or sha256(view).hexdigest() != meta['state_sha']:
                        raise ValueError('Invalid fork payload')
                finally:
                    view.release()
                if len(bank) != len(meta['snaps']):
                    raise ValueError('Invalid fork length')
                for rec, snap in zip(bank, meta['snaps']):
                    for name in ('calib', 'val'):
                        if sha256(rec[name]).hexdigest() != snap[name]['sha256']:
                            raise ValueError('Invalid cached prediction')
                self.entries.move_to_end(path)
                self.hits += 1
                return content, list(bank)
            self.forget(path)
        self.misses += 1
        return None

    def clear(self):
        self.entries.clear()
        self.size = 0


def cache_dirs(base, identity):
    """Cache contains executable code. Use only an explicitly private cache root."""
    base = Path(base).expanduser().absolute()
    key = sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    paths = {}
    for var, leaf in [('TORCHINDUCTOR_CACHE_DIR','inductor'), ('TRITON_CACHE_DIR','triton'),
                      ('CUDA_CACHE_PATH','cuda')]:
        for p in (base, base/key, base/key/leaf):
            p.mkdir(mode=0o700, parents=True, exist_ok=True)
            s = p.lstat()
            if not stat.S_ISDIR(s.st_mode) or (os.name == 'posix' and
                    (s.st_uid != os.getuid() or s.st_mode & 0o077)):
                raise PermissionError(f'Private compiler cache required: {p}')
        paths[var] = str(p)
    return paths


def configure_cache(root, u, depth, batch):
    import importlib.metadata as packages
    base = os.environ.get('LS10_CACHE_HOME')
    if not base:
        return None  # opt-in, never default to a shared writable location
    device = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(['nvidia-smi','--query-gpu=driver_version',
                                      '--format=csv,noheader'], text=True).splitlines()[0]
    sources = [*sorted((root/'src').glob('*.py')), root/'upstream/train.py', root/'requirements.txt']
    identity = dict(u=u, depth=depth, batch=batch, torch=str(torch.__version__),
                    cuda=torch.version.cuda, driver=driver, triton=packages.version('triton'),
                    device=device.name, sm=[device.major,device.minor], python=sys.version,
                    system=platform.platform(), host=platform.node(),
                    files={p.name:sha256(p.read_bytes()).hexdigest() for p in sources},
                    options={k:v for k,v in os.environ.items()
                             if k.startswith(('TORCHINDUCTOR_', 'TRITON_', 'TORCHDYNAMO_'))
                             and not k.endswith('CACHE_DIR')})
    paths = cache_dirs(base, identity)
    os.environ.update(paths)
    return paths
