"""Vary cycle length or reheat data while keeping the update and evaluation grid."""
from pathlib import Path

from cim_common import E
from recipe import ENDS, HALF, OUT as SWEEP, learning_rates

OUT = Path(__file__).resolve().parents[1]
EPOCH_STARTS = (HALF, *ENDS[:-1])
FULL_EPOCHS = len(ENDS) - 1
assert FULL_EPOCHS % 6 == 0
MATCHED_INDICES = (*range(1, FULL_EPOCHS, 2), FULL_EPOCHS)
MATCHED_ROWS = [ENDS[i] for i in MATCHED_INDICES]
SPECS = {
    "mixed_1e2e": {"label": "Alternate one- and two-epoch cycles", "lengths": [1, 2]},
    "rotate_data_2e": {"label": "Rotate 75% subset in the high-LR epoch", "reheat_folds": 4},
}
PHASES = tuple(SPECS)
FLOOR = .02


def fork_rows(_phase):
    return []


def rates(phase, index, end, start, stop, ordinal):
    baseline_lr, wd = learning_rates(index, end, start, stop, 1.)
    if stop == ENDS[-1]:
        return baseline_lr, wd
    if phase == "mixed_1e2e":
        block_start = ordinal - ordinal % 3
        first, last = (block_start, block_start) if ordinal % 3 == 0 else (block_start + 1, block_start + 2)
    else:
        first = ordinal - ordinal % 2
        last = first + 1
    cycle_start, cycle_stop = EPOCH_STARTS[first], ENDS[last]
    fraction = (end - cycle_start) / (cycle_stop - cycle_start)
    return FLOOR + (1. - FLOOR) * (1. - fraction), wd


def reheat_ids(start, count, ordinal, allowed_ids):
    """Retain the absolute position of the partial row and the exact token count."""
    interval_start = EPOCH_STARTS[ordinal]
    partial_offset = (E-1-interval_start) % E
    ids = []
    for pos in range(start-interval_start, start-interval_start+count):
        if pos == partial_offset:
            ids.append(E-1)
        else:
            ids.append(int(allowed_ids[pos - (pos > partial_offset)]))
    return ids
