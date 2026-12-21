#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ${1:?mode required} == score ]]; then
    export CIM_WEIGHT_DEVICE=cuda
fi
exec python reproduction/cycle_budget_d9_balanced_proxy.py "$@"
