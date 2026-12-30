"""Choose once per depth, before any training, with a fresh process after CUDA OOM."""
import json
import os
from grid import micro_options


class RetryProbe(Exception):
    pass


def save(path, value):
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True) + '\n')
    tmp.replace(path)


def selected(home, depth, manifest):
    path = home / 'microbatch' / f'D{depth}.json'
    record = json.loads(path.read_bytes())
    batch = record['batch']
    if record != dict(depth=depth, manifest=manifest, batch=batch) or batch not in micro_options(depth):
        raise ValueError(f'Invalid pinned microbatch in {path}')
    return batch


def probe(home, depth, manifest, job, attempt, oom):
    import fcntl
    folder = home / 'microbatch'
    folder.mkdir(exist_ok=True)
    choices = micro_options(depth)
    pin = folder / f'D{depth}.json'
    with (folder / f'D{depth}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not pin.exists():
            if any((home/'results').glob(f'U*_D{depth}_*/config.json')):
                raise RuntimeError('Missing microbatch decision for existing trajectories')
            for batch in choices:
                failure = folder / f'D{depth}-{batch}.oom.json'
                if failure.exists():
                    info = json.loads(failure.read_bytes())
                    if (info['manifest'],info['depth'],info['batch']) != (manifest,depth,batch):
                        raise ValueError('Incompatible OOM record')
                    continue
                try:
                    result = attempt(batch)
                except oom as error:
                    save(failure, dict(manifest=manifest, depth=depth, batch=batch,
                                       job=job, error=str(error)))
                    if batch == choices[-1]:
                        raise
                    raise RetryProbe(f'D{depth} CUDA OOM at microbatch {batch}') from error
                save(pin, dict(depth=depth, manifest=manifest, batch=batch))
                return batch, result
            raise RuntimeError(f'D{depth} exhausted all microbatches')
        batch = selected(home, depth, manifest)
    # All other workers self-test concurrently. No fallback after a successful probe.
    return batch, attempt(batch)
