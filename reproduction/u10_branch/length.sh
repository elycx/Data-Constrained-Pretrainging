#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction/u10_trunk:$PWD/reproduction:$PWD/reproduction/cycle30_search${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-cim-inductor-grid TRITON_CACHE_DIR=/tmp/xcyle-cim-triton-grid
if [[ "$1" == plan ]]; then
   exec python reproduction/u10_branch/length.py plan
fi
: "${SLURM_JOB_ID:?Submit with Slurm}"
case "$1" in
  train) exec python reproduction/u10_branch/length.py train "${2:-${SLURM_ARRAY_TASK_ID:?}}" ;;
  score|report)
    export CIM_WEIGHT_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
    exec python reproduction/u10_branch/length_score.py "$@" ;;
  *) exit 2 ;;
esac
