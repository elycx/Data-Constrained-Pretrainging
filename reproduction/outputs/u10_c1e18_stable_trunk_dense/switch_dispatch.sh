#!/bin/bash
set -euo pipefail
if [[ "$1" == refine && -f reproduction/outputs/u10_c1e18_stable_trunk_dense/plan.json ]]; then
    exec bash reproduction/u10_trunk/dense_run.sh "$@"
fi
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction:$PWD/reproduction/cycle30_search${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 CIM_WEIGHT_DEVICE=cuda PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-cim-inductor-grid TRITON_CACHE_DIR=/tmp/xcyle-cim-triton-grid
exec python reproduction/u10_trunk/size_search.py "$1" "${2:-${SLURM_ARRAY_TASK_ID:-0}}"
