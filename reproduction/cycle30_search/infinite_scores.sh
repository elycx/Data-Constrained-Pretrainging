#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CIM_WEIGHT_DEVICE=cpu
export SCORE_WORKERS=6 PYTHONUNBUFFERED=1
echo "job=$SLURM_JOB_ID python=$(which python) commit=$(git rev-parse HEAD)"
sha256sum reproduction/cycle30_search/infinite_scores.py
exec python reproduction/cycle30_search/infinite_scores.py
