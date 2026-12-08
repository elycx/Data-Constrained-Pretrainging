"""Schedule arms matched on the pre-cycle checkpoint and snapshot grid."""
from pathlib import Path

from recipe import ENDS, OUT as SWEEP, learning_rates

OUT = Path(__file__).resolve().parents[1]
FLOOR = .08
SPECS = {
    "peak_070": {"label": "Peak 0.70×", "peak": .70},
    "anneal_100_070": {"label": "Peak annealing 1.00× to 0.70×", "peak_end": .70},
    "ramp_010": {"label": "10% linear restart ramp", "ramp": .10},
    "pulse_140": {"label": "1.40× peak, 0.79× shoulder at 16%", "peak": 1.40,
                  "shoulder_at": .16, "shoulder": .79},
    "hold_020": {"label": "20% high plateau, 60% decay, 20% low plateau", "hold": .20},
    "double_restart": {"label": "Two LR restarts per snapshot interval", "restarts": 2},
}
PHASES = tuple(SPECS)


def rates(phase, index, end, start, stop, ordinal):
    if stop == ENDS[-1]:
        return learning_rates(index, end, start, stop, 1.)
    spec = SPECS[phase]
    fraction = (end - start) / (stop - start)
    peak = spec.get("peak", 1.)
    weight_decay = .7 + .3 * fraction
    if "peak_end" in spec:
        full_cycles = len(ENDS) - 1
        peak += (spec["peak_end"] - peak) * ordinal / (full_cycles - 1)
    if "ramp" in spec and fraction <= spec["ramp"]:
        return FLOOR + (peak - FLOOR) * fraction / spec["ramp"], weight_decay
    if "ramp" in spec:
        fraction = (fraction - spec["ramp"]) / (1. - spec["ramp"])
    if "shoulder" in spec:
        shoulder_at, shoulder = spec["shoulder_at"], spec["shoulder"]
        if fraction <= shoulder_at:
            return peak + (shoulder - peak) * fraction / shoulder_at, weight_decay
        fraction = (fraction - shoulder_at) / (1. - shoulder_at)
        peak = shoulder
    if "hold" in spec:
        hold = spec["hold"]
        fraction = min(1., max(0., (fraction - hold) / (1. - 2. * hold)))
    if "restarts" in spec:
        fraction *= spec["restarts"]
        if fraction > 1.:
            fraction -= 1.
    return FLOOR + (peak - FLOOR) * (1. - fraction), weight_decay
