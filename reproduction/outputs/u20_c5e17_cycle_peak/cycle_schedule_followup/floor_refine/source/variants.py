"""Probe the learning-rate floor while preserving the original cycle grid."""
import json
from pathlib import Path

from recipe import ENDS, OUT as SWEEP, learning_rates

OUT = Path(__file__).resolve().parents[1]
SPECS = json.loads((OUT / "variants.json").read_text())
PHASES = tuple(SPECS)


def rates(phase, index, end, start, stop, ordinal):
    if stop == ENDS[-1]:
        return learning_rates(index, end, start, stop, 1.)
    fraction = (end - start) / (stop - start)
    spec = SPECS[phase]
    floor, peak = spec["floor"], spec.get("peak", 1.)
    return floor + (peak - floor) * (1. - fraction), .7 + .3 * fraction
