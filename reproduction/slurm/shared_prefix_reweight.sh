#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
conda_init=/cfs/software/miniconda3/etc/profile.d/conda.sh
if [[ -r "$conda_init" ]]; then
  source "$conda_init"
  conda activate llmenv
else
  printf 'Conda initializer unavailable on %s; using the project interpreter.\n' "$(hostname)" >&2
fi
export PREFIX_U=20000000 PREFIX_DEPTH=9 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
fractions=(0 10 100)
fraction="${fractions[SLURM_ARRAY_TASK_ID]}"
if [[ "$1" == score ]]; then
  export CIM_WEIGHT_DEVICE=cpu
  export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
else
  export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-shared-reweight-$fraction"
fi
mode="$1"
shift
exec "$PWD/.venv/bin/python" reproduction/shared_prefix/reweight.py "$mode" "$fraction" "$@"
