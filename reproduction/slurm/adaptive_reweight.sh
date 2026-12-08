#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-adaptive-d9-inductor
export TRITON_CACHE_DIR=/tmp/xcyle-adaptive-d9-triton
export CIM_WEIGHT_DEVICE=cuda
case "$1" in
  train|score) exec "$PWD/.venv/bin/python" reproduction/cim_high/adaptive_reweight.py "$1" ;;
  *) exit 2 ;;
esac
