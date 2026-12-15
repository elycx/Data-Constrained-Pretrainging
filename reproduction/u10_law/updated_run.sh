#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction/u10_trunk:$PWD/reproduction:$PWD/reproduction/cycle30_search${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 CIM_WEIGHT_DEVICE=cuda PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-cim-inductor-grid TRITON_CACHE_DIR=/tmp/xcyle-cim-triton-grid
idx=${1:-${SLURM_ARRAY_TASK_ID}}
python reproduction/u10_law/updated_grid.py train "$idx"
exec python reproduction/u10_law/updated_grid.py score "$idx"
