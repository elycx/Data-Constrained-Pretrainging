#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-inductor-d9"
export TRITON_CACHE_DIR="/tmp/xcyle-cim-triton-d9"
if [[ ${1:?mode required} == train ]]; then
    set -- train "${SLURM_ARRAY_TASK_ID:?array task required}"
fi
exec python reproduction/cycle_budget_d9_peak_lr_30.py "$@"
