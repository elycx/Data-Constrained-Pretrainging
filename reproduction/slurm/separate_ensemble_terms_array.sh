#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
models=(constant_snapshot variable_snapshot shared_gate shared_shape M_shape M_shape_gate knee knee_gate)
exec .venv/bin/python -u reproduction/analysis/fit_separate_ensemble_terms.py --model "${models[$SLURM_ARRAY_TASK_ID]}"
