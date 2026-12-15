#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction:$PWD/reproduction/cycle30_search${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 CIM_WEIGHT_DEVICE=cuda PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-cim-inductor-grid TRITON_CACHE_DIR=/tmp/xcyle-cim-triton-grid
if [[ "$1" == refine ]]; then
  slot=${2:-${SLURM_ARRAY_TASK_ID}}
  depths=(10 9)
  groups=(0 1 2 3 5 6 7 8)
  depth=${depths[slot/8]}
  group=${groups[slot%8]}
else
  depth=$1
  group=$2
fi
python reproduction/u10_trunk/dense_search.py train "$depth" "$group"
exec python reproduction/u10_trunk/dense_search.py score "$depth" "$group"
