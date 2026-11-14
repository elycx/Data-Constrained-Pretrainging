#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
case_names=(k80 k96 k112 k128)
case_name="${case_names[$SLURM_ARRAY_TASK_ID]}"
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$PWD/reproduction/outputs/cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-inductor-${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="/tmp/xcyle-triton-${SLURM_JOB_ID}"
python -m pip freeze > "reproduction/outputs/u10_n50_b128/$case_name/environment.txt"
nvidia-smi
python reproduction/u10_n50_b128.py train --case "$case_name" --device-batch-size 40
python reproduction/u10_n50_b128_selection.py --case "$case_name"
