#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
case_names=(k32 k40 k48 k56 k64)
case_name="${case_names[$SLURM_ARRAY_TASK_ID]}"
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$PWD/reproduction/outputs/cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-inductor-${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="/tmp/xcyle-triton-${SLURM_JOB_ID}"
python -m pip freeze > "reproduction/outputs/u20_n100_b64/$case_name/environment.txt"
nvidia-smi
python reproduction/u20_n100.py train --case "$case_name" --device-batch-size 40
python reproduction/u20_n100_selection.py --case "$case_name"
