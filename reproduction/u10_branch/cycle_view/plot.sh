#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
: "${SLURM_JOB_ID:?Submit with Slurm}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec python reproduction/u10_branch/cycle_view/plot.py
