#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
case_name="$1"
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
python -m pip freeze > "reproduction/outputs/snapshot_selection/$case_name/environment.txt"
python reproduction/snapshot_selection.py worker --case "$case_name"
