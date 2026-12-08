#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
shapes=(power power bounded bounded)
gates=(0 1 0 1)
exec .venv/bin/python -u reproduction/analysis/fit_two_stage_law.py --shape "${shapes[$SLURM_ARRAY_TASK_ID]}" --gate "${gates[$SLURM_ARRAY_TASK_ID]}"
