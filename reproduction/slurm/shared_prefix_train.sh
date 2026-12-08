#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-shared-prefix-d9
exec python reproduction/shared_prefix/train.py "${SLURM_ARRAY_TASK_ID}"
