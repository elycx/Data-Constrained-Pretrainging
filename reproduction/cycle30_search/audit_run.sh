#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CIM_WEIGHT_DEVICE=cuda
export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-cim-inductor-grid TRITON_CACHE_DIR=/tmp/xcyle-cim-triton-grid
export PYTHONPATH="$PWD/reproduction${PYTHONPATH:+:$PYTHONPATH}"
exec python reproduction/cycle30_search/equal15_audit.py "$@"
