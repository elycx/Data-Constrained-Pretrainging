#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
models=(power_nll power_huber shifted_nll shifted_huber softplus_nll softplus_huber bounded_nll bounded_huber interaction_nll interaction_huber oracle_power_huber oracle_bounded_huber quadratic_nll)
exec .venv/bin/python -u reproduction/analysis/fit_law_alternatives.py --model "${models[$SLURM_ARRAY_TASK_ID]}"
