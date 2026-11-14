#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
case_names=(b32_p0 b32_p8 b32_p16 b32_p20 b32_p24 b32_p28 b32_p32 b64_p32 b64_p40 b64_p48 b64_p56 b64_p64)
case_name="${case_names[$SLURM_ARRAY_TASK_ID]}"
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
python -m pip freeze > "reproduction/outputs/snapshot_selection_fast/$case_name/environment.txt"
python reproduction/snapshot_selection_fast.py worker --case "$case_name"
