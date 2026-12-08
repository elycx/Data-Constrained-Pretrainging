"""Peak-only comparison for the existing two-epoch linear schedule."""
from pathlib import Path

from cim_common import E
from recipe import ENDS, HALF, OUT as SWEEP, learning_rates

OUT = Path(__file__).resolve().parents[1]
FLOOR = .02
EPOCH_STARTS = (HALF, *ENDS[:-1])
FULL_EPOCHS = len(ENDS) - 1
assert FULL_EPOCHS % 2 == 0
assert all(end - start == E for start, end in zip(EPOCH_STARTS, ENDS) if end != ENDS[-1])
MATCHED_INDICES = (*range(1, FULL_EPOCHS, 2), FULL_EPOCHS)
MATCHED_ROWS = [ENDS[i] for i in MATCHED_INDICES]
SPECS = {
    "linear_peak_120": {"label": "Two-epoch linear decay, peak 1.20×", "peak": 1.2},
    "linear_peak_150": {"label": "Two-epoch linear decay, peak 1.50×", "peak": 1.5},
    "linear_peak_200": {"label": "Two-epoch linear decay, peak 2.00×", "peak": 2.0},
}
PHASES = tuple(SPECS)


def fork_rows(_phase):
    return []


def rates(phase, index, end, start, stop, ordinal):
    baseline_lr, wd = learning_rates(index, end, start, stop, 1.)
    if stop == ENDS[-1]:
        return baseline_lr, wd
    first = ordinal - ordinal % 2
    cycle_start, cycle_stop = EPOCH_STARTS[first], ENDS[first + 1]
    fraction = (end - cycle_start) / (cycle_stop - cycle_start)
    return FLOOR + (SPECS[phase]["peak"] - FLOOR) * (1. - fraction), wd
