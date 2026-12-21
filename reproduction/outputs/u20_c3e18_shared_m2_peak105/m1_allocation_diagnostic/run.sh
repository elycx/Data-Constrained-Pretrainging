#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8 CIM_WEIGHT_DEVICE=cuda
export PYTHONPATH="$PWD/reproduction${PYTHONPATH:+:$PYTHONPATH}"
exec python reproduction/outputs/u20_c3e18_shared_m2_peak105/m1_allocation_diagnostic/score.py
