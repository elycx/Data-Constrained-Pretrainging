#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS" MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS"
if [[ ${1:-} == report ]]; then
    exec python reproduction/cycle_budget_d9_high_inference.py report
fi
arms=(m1 m2 asymmetric balanced)
exec python reproduction/cycle_budget_d9_high_inference.py "${arms[${SLURM_ARRAY_TASK_ID:?}]}"
