"""Fixed 20M-token budget and exact row schedule for the peak-LR sweep."""
from pathlib import Path

from cim_common import L, MODELS, U, schedule, targets_at

OUT = Path(__file__).resolve().parents[1]
NOMINAL_FLOPS = 500_000_000_000_000_000
DEPTH = 8
SEED = 0
PEAKS = {"original": 1.0, "peak_1p2": 1.2, "peak_1p4": 1.4}

model = next(row for row in MODELS if int(row["depth"]) == DEPTH)
N = int(model["N_paper"])
ROW_FLOPS = L * int(model["train_flops_per_padded_token"])
ROWS = NOMINAL_FLOPS // ROW_FLOPS
HALF, ENDS, BATCHES = schedule(ROWS)
R = targets_at(ROWS) / U
WARMUP = min(200, max(1, len(BATCHES) // 10))
PREFIX_STEPS = next(i for i, (_, end) in enumerate(BATCHES, 1) if end == HALF)
PREFIX_EVAL_ROWS = sorted({end for start, end in BATCHES[:PREFIX_STEPS]
                           if targets_at(start) // U < targets_at(end) // U} | {HALF})
TRAIN_FLOPS = ROWS * ROW_FLOPS

RECIPE = dict(U=U, depth=DEPTH, N=N, seed=SEED, nominal_flops=NOMINAL_FLOPS,
              training_flops=TRAIN_FLOPS, training_target_tokens=targets_at(ROWS),
              rows=ROWS, R=R, updates=len(BATCHES), warmup_updates=WARMUP,
              prefix_rows=HALF, prefix_updates=PREFIX_STEPS,
              prefix_epochs=targets_at(HALF) / U, candidates=len(ENDS),
              cycle_lr_floor=.08, peaks=PEAKS)


def learning_rates(index, end, cycle_start, cycle_end, peak):
    if index < WARMUP:
        multiplier = (index + 1) / WARMUP
        return multiplier, multiplier
    if end <= HALF:
        return 1., 1.
    fraction = (end - cycle_start) / (cycle_end - cycle_start)
    return 1. - .92 * fraction + (peak - 1.) * (1. - fraction), .7 + .3 * fraction
