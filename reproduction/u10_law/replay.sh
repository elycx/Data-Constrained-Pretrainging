#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction/u10_trunk:$PWD/reproduction:$PWD/reproduction/cycle30_search${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1 CIM_WEIGHT_DEVICE=cuda PYTHONUNBUFFERED=1
export U10_REPLAY_DIR="${U10_REPLAY_DIR:-$PWD/.u10-replay}"
if [[ ${1:-} == check ]]; then
    exec python reproduction/u10_law/replay.py check
fi
: "${SLURM_JOB_ID:?Submit with sbatch}"
slot=${1:-${SLURM_ARRAY_TASK_ID:?Missing task index}}
export TORCHINDUCTOR_CACHE_DIR="/tmp/$USER-cim-inductor-grid" TRITON_CACHE_DIR="/tmp/$USER-cim-triton-grid"
python reproduction/u10_law/replay.py train "$slot"
exec python reproduction/u10_law/replay.py score "$slot"
