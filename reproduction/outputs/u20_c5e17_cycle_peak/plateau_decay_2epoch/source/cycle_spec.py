"""Two-epoch cycles on the frozen one-epoch batch and evaluation grid."""
from cim_common import E
from recipe import ENDS, HALF, learning_rates

PHASE = "plateau_decay_2epoch"
EPOCH_STARTS = [HALF, *ENDS[:-1]]
full_epochs = [end for start, end in zip(EPOCH_STARTS, ENDS, strict=True) if end - start == E]
paired_epochs = len(full_epochs) // 2 * 2
PLATEAU_ENDS = frozenset(full_epochs[:paired_epochs:2])
CYCLE_ENDS = [*full_epochs[1:paired_epochs:2], *ENDS[paired_epochs:]]
MATCHED_INDICES = [i for i, end in enumerate(ENDS) if end in CYCLE_ENDS]


def phase_rates(index, end, epoch_start, epoch_end):
    baseline_lr, weight_decay = learning_rates(index, end, epoch_start, epoch_end, 1.)
    return (1. if epoch_end in PLATEAU_ENDS else baseline_lr), weight_decay
