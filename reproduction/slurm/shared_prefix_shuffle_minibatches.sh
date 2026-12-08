#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
conda_init=/cfs/software/miniconda3/etc/profile.d/conda.sh
if [[ -r "$conda_init" ]]; then
  source "$conda_init"
  conda activate llmenv
fi
export PREFIX_U=20000000 PREFIX_DEPTH=9 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CIM_WEIGHT_DEVICE=cuda TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-prefix-shuffle-d9
fractions=(0 10 100)
exec "$PWD/.venv/bin/python" reproduction/shared_prefix/shuffle_minibatches.py "${fractions[${SLURM_ARRAY_TASK_ID:?}]}"
