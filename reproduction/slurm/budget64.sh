#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
case_name="$1"
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$PWD/reproduction/outputs/cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-inductor-${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="/tmp/xcyle-triton-${SLURM_JOB_ID}"
python -m pip freeze > "reproduction/outputs/budget64/$case_name/environment.txt"
nvidia-smi
python reproduction/budget64.py train --case "$case_name"
python reproduction/budget64.py score --case "$case_name"
