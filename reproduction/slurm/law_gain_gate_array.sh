#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
models=(gain_power_nll gain_power_huber gain_bounded_nll gain_bounded_huber)
exec .venv/bin/python -u reproduction/analysis/fit_law_alternatives.py --model "${models[$SLURM_ARRAY_TASK_ID]}"
