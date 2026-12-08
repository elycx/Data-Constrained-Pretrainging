#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
case_names=(k80 k96 k112 k128)
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
python reproduction/rescore_original_selection.py --case "${case_names[$SLURM_ARRAY_TASK_ID]}"
