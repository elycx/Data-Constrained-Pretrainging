#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 CIM_WEIGHT_DEVICE=cpu
export PYTHONPATH="$PWD/reproduction${PYTHONPATH:+:$PYTHONPATH}"
test -n "${SLURM_JOB_ID:?}"
python -u reproduction/outputs/paper_u10_c1e18/diagnostics/stable.py
