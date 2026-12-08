#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
exec python reproduction/cim_high/cim_validate.py "$@"
