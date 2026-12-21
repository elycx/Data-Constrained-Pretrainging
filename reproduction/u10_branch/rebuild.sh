#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction/u10_trunk:$PWD/reproduction:$PWD/reproduction/cycle30_search${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 CIM_WEIGHT_DEVICE=cuda PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-cim-inductor-grid TRITON_CACHE_DIR=/tmp/xcyle-cim-triton-grid
if [[ ${1:-} == plan ]]; then
    python reproduction/u10_branch/check.py
    exec python reproduction/u10_branch/rebuild.py plan
fi
: "${SLURM_JOB_ID:?Submit with Slurm}"
python reproduction/u10_branch/rebuild.py train
python reproduction/u10_branch/rebuild.py verify
exec python reproduction/u10_branch/run.py branches
