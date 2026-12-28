"""Offline elapsed-time scenarios for seed 0, including evaluation. Never launches jobs."""
import argparse
import csv
import heapq
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from design import grid
from reuse import RATE, paths, shared_cost
from training_recipe import WARMUP, TOKENS, L


def schedule(tasks, workers):
    # In-order, nonpreemptive, no queue delays between array elements.
    free = [0.] * workers
    for _, hours in tasks:
        heapq.heapreplace(free, free[0] + hours)
    return max(free)


def estimate(mode, speedup=1., setup_minutes=0.):
    data = json.loads((ROOT / 'configs/data.json').read_bytes())
    eval_tokens = sum((data['splits'][k]['tokens'] - 1) // L * L for k in ('calib', 'val'))
    assert eval_tokens == 12095488
    prior = set()
    gpu = train = portable = main = extra = snapshots = 0
    phases = ['first4'] + (['same7'] if mode == 'same10' else [])
    if mode != 'first4':
        phases.append(mode)
    for phase in phases:
        groups = defaultdict(list)
        for r in grid(phase, 20):
            if r['prefix_group'] not in prior:
                groups[r['prefix_group']].append(r)
        prior.update(groups)
        tasks = []
        for rows in groups.values():
            r = rows[0]
            cost = shared_cost(paths(rows))
            steps, remainder = divmod(cost * 40, 6 * r['N'] * 20_000_000)
            epochs, partial = divmod(steps - WARMUP, 40)
            assert remainder == partial == 0
            snapshots += epochs
            hours = cost / 1e18 * RATE
            # Timing heuristic only. Never add evaluation to scientific FLOP budgets.
            wall = hours * (1 + epochs * eval_tokens / (3 * steps * TOKENS)) / speedup
            wall += setup_minutes / 60
            tasks.append((r['depth'], wall))
            train += hours
            gpu += wall
        portable += schedule(tasks, 4)
        main += schedule([t for t in tasks if t[0] != 10], 9)
        extra += schedule([t for t in tasks if t[0] == 10], 9)
    return train, gpu, portable, max(main, extra), snapshots


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speedup',type=float,default=1.,help='Assumed throughput multiplier for training and evaluation')
    parser.add_argument('--setup-minutes',type=float,default=0.,help='One-time overhead per task, including compilation and GPU checks')
    args=parser.parse_args()
    if not (math.isfinite(args.speedup) and args.speedup>0 and math.isfinite(args.setup_minutes) and args.setup_minutes>=0):
        parser.error('Invalid timing assumptions')
    print('mode     ref_train_h  projected_GPUh  portable_4h  two_arrays_h  snapshots')
    with (ROOT/'configs/u20/costs.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            train, gpu, portable, split, snaps = estimate(r['mode'], args.speedup, args.setup_minutes)
            assert math.isclose(train, float(r['shared_hours']), rel_tol=1e-12)
            print(f"{r['mode']:8} {train:11.1f} {gpu:15.1f} {portable:12.1f} {split:13.1f} {snaps:10}")
