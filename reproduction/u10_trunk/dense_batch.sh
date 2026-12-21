#!/bin/bash
set -euo pipefail
depths=(8 9 10 11 13 12 12 12 12 12 12 12 12 12)
groups=(4 4 4 4 4 4 0 1 2 3 5 6 7 8)
slot=${SLURM_ARRAY_TASK_ID}
exec bash reproduction/u10_trunk/dense_run.sh "${depths[slot]}" "${groups[slot]}"
