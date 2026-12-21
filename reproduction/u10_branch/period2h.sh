#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction/u10_trunk:$PWD/reproduction:$PWD/reproduction/cycle30_search${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1 CIM_WEIGHT_DEVICE=cuda
export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-cim-inductor-grid TRITON_CACHE_DIR=/tmp/xcyle-cim-triton-grid
if [[ "$1" != plan ]]; then
    : "${SLURM_JOB_ID:?Submit with Slurm}"
fi
if [[ "$1" == plan ]]; then exec python reproduction/u10_branch/period2h.py "$@"; fi
remaining=$((1797521900-$(date +%s)))
if (( remaining < 60 )); then exit 0; fi
exec timeout -k 15s "$remaining" python reproduction/u10_branch/period2h.py "$@"
