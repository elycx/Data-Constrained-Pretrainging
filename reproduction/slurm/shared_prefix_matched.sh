#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 CIM_WEIGHT_DEVICE=cuda
export PREFIX_U=$1
exec python reproduction/shared_prefix/rescore_matched.py "${SLURM_ARRAY_TASK_ID:-report}"
