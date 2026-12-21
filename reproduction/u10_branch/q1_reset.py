"""Run the q=1 half-budget recipe twice in sequence, removing warmup #2."""
import fcntl
import gc
import math
import os
import shutil
import socket
import sys
import tempfile
from pathlib import Path

import q1_pair as pair
from q1_joint import atomic_json, data, digest, read

OUT = pair.OUT.parent / 'q1_reset'
FULL = pair.q.OUT / pair.FULL


def segments(c):
    # Reconstruct actual batches, including the short update at each epoch end.
    start = c.get('row_offset', 0)
    for n in [c['leading']] + [c['E']] * c['epochs']:
        end = start + n
        for a in range(start, end, 240):
            yield a, min(a + 240, end)
        start = end


def plan():
    half = pair.plan()
    assert not pair.U20 and half['q'] == 1 and half['batch'] == 30
    for seed in (0, 1):
        old = read(pair.OUT / f'seed{seed}/complete.json')
        assert old['config'] == dict(half, key=f'seed{seed}', seed=seed)
    for split, info in half['data'].items():
        assert digest(data(half['U']) / f'{split}.bin') == info['sha256']
    batches = list(segments(half))
    off = batches[199][1]
    warm = half['warm']
    rest = half['leading'] + warm * half['E'] - off
    assert 0 < rest < half['E'] and half['stages'][:warm] == ['prefix'] * warm
    rf, rem = divmod(half['flops'], half['rows'])
    assert not rem
    second = dict(half, key='restart', seed=1, warm=0, leading=rest, row_offset=off,
                  skipped_updates=200, epochs=half['epochs'] - warm,
                  stages=half['stages'][warm:], first=half['first'] - warm,
                  rows=half['rows'] - off, flops=(half['rows'] - off) * rf)
    assert list(segments(second)) == batches[200:]
    assert second['stages'].count('decay') == half['decays'] == 31
    assert second['stages'][second['first']-1] == 'decay'
    result = dict(first=half, second=second, updates=[len(batches), len(batches)-200],
                  total_flops=half['flops'] + second['flops'], removed_flops=off*rf,
                  pair=read(pair.OUT/'comparison.json'), full_key=pair.FULL)
    print('PLAN', result['total_flops'], result['updates'], 'skip rows', off,
          'residual rows', rest, 'snapshots', half['epochs'], second['epochs'])
    return result


def stage(c, dest, bulk, initial=None):
    import torch
    from cycle_grid import runtime as rt
    from q1_pair_train import train
    bulk.mkdir(exist_ok=True)
    dest.mkdir(exist_ok=True)
    if not (dest/'complete.json').exists():
        train(c, dest, bulk, None, checkpoint_every=5, initial_weights=initial)
        gc.collect()
        torch.cuda.empty_cache()
    done = read(dest/'complete.json')
    snaps = done['snapshots']
    assert done['config'] == c and [s['role'] for s in snaps] == c['stages']
    assert [s['anchor'] for s in snaps] == list(range(1, c['epochs'] + 1))
    for split in rt.SPLITS:
        assert rt.pack_path(bulk,split).stat().st_size == sum(s[split]['bytes'] for s in snaps)
    weights = dest/'last.pt'
    if not (dest/'weights.json').exists():
        state = rt.saved_state(bulk)
        assert state['identity'] == c and state['snapshots'] == snaps and state['completed'] == c['epochs']
        updates = len(list(segments(c)))
        assert {v['step'] for v in state['optimizer']['state'].values() if 'step' in v} == {updates}
        assert any('momentum_buffer' in v for v in state['optimizer']['state'].values())
        tmp = dest/'last.pt.tmp'
        torch.save(state['model'], tmp)
        tmp.replace(weights)
        atomic_json(dest/'weights.json',dict(sha256=digest(weights), epoch=c['epochs'],
                                            updates=updates, validation_nll=snaps[-1]['val']['nll']))
    assert digest(weights) == read(dest/'weights.json')['sha256']
    return weights, snaps


def run():
    import torch
    from cycle_grid import runtime as rt
    job = os.environ['SLURM_JOB_ID']
    cfg = plan()
    print('ENV', job, torch.__version__, torch.cuda.get_device_name(), sys.executable)
    assert read(OUT/'plan.json') == cfg
    if (OUT/'comparison.json').exists():
        print('Already scored', read(OUT/'comparison.json'))
        return
    pointer = OUT/'scratch.json'
    if not pointer.exists():
        assert shutil.disk_usage('/tmp').free > 21 * 2**30
        path = tempfile.mkdtemp(prefix='xcyle_q1_reset_', dir='/tmp')
        atomic_json(pointer,dict(host=socket.gethostname(), path=path))
    loc = read(pointer)
    root = Path(loc['path'])
    assert loc['host'] == socket.gethostname() and root.is_dir()
    assert root.parent == Path('/tmp') and root.name.startswith('xcyle_q1_reset_')
    first, second = root/'first', root/'second'
    w, a = stage(cfg['first'], OUT/'first', first)
    c = dict(cfg['second'], initial_sha256=read(OUT/'first/weights.json')['sha256'])
    _, b = stage(c, OUT/'second', second, w)
    assert read(OUT/'second/boundary.json')['weights'] == c['initial_sha256']
    gc.collect()
    torch.cuda.empty_cache()
    from q1_reset_score import compare
    compare(OUT, pair.OUT, FULL, cfg, [(first,a),(second,b)])
    assert (OUT/'comparison.json').is_file()
    for bulk in (first, second):
        rt.release_scratch(bulk)
        (bulk/'work').rmdir()
        bulk.rmdir()
    root.rmdir()


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    with (OUT/'run.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sys.argv[1] == 'plan':
            cfg = plan()
            if (OUT/'plan.json').exists():
                assert read(OUT/'plan.json') == cfg
            else:
                atomic_json(OUT/'plan.json',cfg)
        else:
            assert sys.argv[1] == 'train'
            run()
