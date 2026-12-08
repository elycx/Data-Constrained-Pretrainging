#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-inductor-d8"
export TRITON_CACHE_DIR="/tmp/xcyle-cim-triton-d8"
if [[ ${1:?mode required} == train ]]; then
    offsets=(-10 -5 5 10)
    offset=${offsets[${2:-${SLURM_ARRAY_TASK_ID:?}}]}
    exec python reproduction/cycle_compute_curve.py train "$offset"
elif [[ $1 == report ]]; then
    exec python reproduction/cycle_compute_curve.py report
else
    exit 2
fi
