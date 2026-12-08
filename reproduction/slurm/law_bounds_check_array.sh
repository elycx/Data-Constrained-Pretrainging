#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
models=(shifted_nll_wide softplus_nll_wide)
exec .venv/bin/python -u reproduction/analysis/fit_law_alternatives.py --model "${models[$SLURM_ARRAY_TASK_ID]}"
