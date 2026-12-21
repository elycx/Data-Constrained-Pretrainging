#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction:$PWD/reproduction/u10_trunk:$PWD/reproduction/cycle30_search${PYTHONPATH:+:$PYTHONPATH}"
export CIM_WEIGHT_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
: "${SLURM_JOB_ID:?Submit with Slurm}"
case "$1" in
  score) exec python -u reproduction/u10_branch/ablation_score.py ;;
  report) exec python -u reproduction/u10_branch/ablation_report.py ;;
  *) exit 2 ;;
esac
