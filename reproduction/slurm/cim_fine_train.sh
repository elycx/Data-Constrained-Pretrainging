#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$PWD/reproduction/outputs/cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-fine-inductor-${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="/tmp/xcyle-cim-fine-triton-${SLURM_JOB_ID}"
exec python reproduction/cim_fine/cim_train.py "$@"
