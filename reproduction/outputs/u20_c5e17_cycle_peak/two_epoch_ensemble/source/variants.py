"""Two-epoch schedules on the frozen batch and snapshot grid."""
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
    "linear_2e": {"label": "Two-epoch linear decay"},
    "hold_cool_2e": {"label": "Half-epoch peak and floor holds", "hold": .25},
    "pulse_2e": {"label": "Short high peak with longer cooldown", "peak": 1.35, "power": 1.7},
    "reset_momentum_2e": {"label": "Reset first moments at each two-epoch restart", "reset": True},
    "fork2_2e": {"label": "Two 16-epoch tails after four shared epochs", "shared": 4, "tail": 16, "branches": 2},
    "fork3_2e": {"label": "Three 10-epoch tails after six shared epochs", "shared": 6, "tail": 10, "branches": 3},
    "wd_decay_2e": {"label": "Two-epoch LR with WD decaying to 0.2x", "wd_curve": "decay"},
    "wd_flat_2e": {"label": "Two-epoch LR with flat WD", "wd_curve": "flat"},
    "wd_rise_2e": {"label": "Two-epoch LR with WD rising to 1.8x", "wd_curve": "rise"},
    "wd_linear_2e": {"label": "Two-epoch linear LR and continuous linear WD", "wd_curve": "linear_2e"},
    "wd_linear_2e_floor_008": {
        "label": "Two-epoch linear LR floor 0.08 and continuous linear WD",
        "wd_curve": "linear_2e", "lr_floor": .08,
    },
}
PHASES = tuple(SPECS)


def fork_rows(phase):
    spec = SPECS[phase]
    if "branches" not in spec:
        return []
    shared, tail, branches = (spec[key] for key in ("shared", "tail", "branches"))
    assert shared + branches * tail == FULL_EPOCHS and shared % 2 == tail % 2 == 0
    return [EPOCH_STARTS[shared + branch * tail] for branch in range(branches)]


def rates(phase, index, end, start, stop, ordinal):
    baseline_lr, wd = learning_rates(index, end, start, stop, 1.)
    if stop == ENDS[-1]:
        return baseline_lr, wd
    spec = SPECS[phase]
    first = ordinal - ordinal % 2
    cycle_start, cycle_stop = EPOCH_STARTS[first], ENDS[first + 1]
    fraction = (end - cycle_start) / (cycle_stop - cycle_start)
    if "hold" in spec:
        hold = spec["hold"]
        fraction = min(1., max(0., (fraction - hold) / (1. - 2. * hold)))
    peak, power = spec.get("peak", 1.), spec.get("power", 1.)
    lr_floor = spec.get("lr_floor", FLOOR)
    lr = lr_floor + (peak - lr_floor) * (1. - fraction)**power
    wd_curve = spec.get("wd_curve")
    if wd_curve == "decay":
        wd *= 1. - .8 * fraction
    elif wd_curve == "rise":
        wd *= 1. + .8 * fraction
    elif wd_curve == "flat":
        wd = .7
    elif wd_curve == "linear_2e":
        wd = .7 + .3 * fraction
    return lr, wd
