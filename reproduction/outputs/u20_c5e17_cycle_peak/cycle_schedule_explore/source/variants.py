"""Turn-key schedule alternatives on the frozen one-epoch cycle grid."""
import math
from pathlib import Path

from recipe import ENDS, OUT as SWEEP, learning_rates

OUT = Path(__file__).resolve().parents[1]
SPECS = {
    "peak_085": {"label": "Peak 0.85×", "peak": .85},
    "peak_105": {"label": "Peak 1.05×", "peak": 1.05},
    "cosine": {"label": "Cosine decay", "shape": "cosine"},
    "front_loaded_decay": {"label": "Early LR decay", "shape": "early"},
    "back_loaded_decay": {"label": "Late LR decay", "shape": "late"},
    "floor_002": {"label": "LR floor 0.02×", "floor": .02},
    "floor_018": {"label": "LR floor 0.18×", "floor": .18},
    "wd_flat_085": {"label": "Constant WD 0.85×", "wd": .85},
    "alternating_085_115": {"label": "Alternate peaks 0.85× / 1.15×", "alternating": [.85, 1.15]},
}
PHASES = tuple(SPECS)


def rates(phase, index, end, start, stop, ordinal):
    spec = SPECS[phase]
    if stop == ENDS[-1]:
        return learning_rates(index, end, start, stop, 1.)
    f = (end - start) / (stop - start)
    shape = spec.get("shape", "linear")
    decay = {
        "linear": lambda x: 1. - x,
        "cosine": lambda x: .5 * (1. + math.cos(math.pi * x)),
        "early": lambda x: (1. - x)**2,
        "late": lambda x: 1. - x*x,
    }[shape](f)
    floor = spec.get("floor", .08)
    peak = spec.get("peak", 1.)
    if "alternating" in spec:
        peak = spec["alternating"][ordinal % len(spec["alternating"])]
    lr = floor + (peak - floor) * decay
    return lr, spec.get("wd", .7 + .3*f)
