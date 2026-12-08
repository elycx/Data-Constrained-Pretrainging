#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
conda_init=/cfs/software/miniconda3/etc/profile.d/conda.sh
if [[ -r "$conda_init" ]]; then
  source "$conda_init"
  conda activate llmenv
fi
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-u10-prefix-freeze-inductor
export CIM_WEIGHT_DEVICE=cuda
mode="$1"
if [[ "$mode" == train ]]; then
  set -- "$mode" --index "${SLURM_ARRAY_TASK_ID:?}"
fi
exec "$PWD/.venv/bin/python" reproduction/fork_weighted_greedy.py "$@"
