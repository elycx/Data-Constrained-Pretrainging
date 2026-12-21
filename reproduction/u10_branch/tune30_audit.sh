#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction/u10_trunk:$PWD/reproduction:$PWD/reproduction/cycle30_search${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1
: "${SLURM_JOB_ID:?Submit with Slurm}"
exec python -u reproduction/u10_branch/tune30_audit.py "$@"
