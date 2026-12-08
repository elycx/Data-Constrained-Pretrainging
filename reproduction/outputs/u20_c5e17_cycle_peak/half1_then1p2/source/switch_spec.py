"""Schedule for a peak increase after half of the cycle phase."""
from recipe import BATCHES, ENDS

PHASE = "half1_then1p2"
EARLY_PEAK = 1.
LATE_PEAK = 1.2
EARLY_CYCLES = len(ENDS) // 2
SWITCH_ROW = ENDS[EARLY_CYCLES - 1]
SWITCH_UPDATE = next(i for i, (_, end) in enumerate(BATCHES, 1) if end == SWITCH_ROW)


def peak_at(end):
    return EARLY_PEAK if end <= SWITCH_ROW else LATE_PEAK
