#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
conda_init=/cfs/software/miniconda3/etc/profile.d/conda.sh
if [[ -r "$conda_init" ]]; then
  source "$conda_init"
  conda activate llmenv
else
  printf 'Conda initializer unavailable on %s; using the existing llmenv-backed project interpreter.\n' "$(hostname)" >&2
fi
export PATH="$PWD/.venv/bin:$PATH"
python="$PWD/.venv/bin/python"
if [[ ! -x "$python" ]]; then
  printf 'Project Python is not executable on %s: %s\n' "$(hostname)" "$python" >&2
  exit 1
fi
export PREFIX_DEPTH=9 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
if [[ "$1" == prefix || "$1" == pulse ]]; then
  "$python" -c 'import torch; assert torch.cuda.is_available()'
else
  export CIM_WEIGHT_DEVICE="${CIM_WEIGHT_DEVICE:-cuda}"
  if [[ "$CIM_WEIGHT_DEVICE" == cpu ]]; then
    export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
  fi
fi
case "$1" in
  prefix)
    export PREFIX_U=$((20000000 + SLURM_ARRAY_TASK_ID * 10000000))
    export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-shared-short-u${PREFIX_U}"
    exec "$python" reproduction/shared_prefix/train.py 10 --seconds 8700
    ;;
  pulse)
    export PREFIX_U=20000000 TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-shared-prefix-d9
    exec "$python" reproduction/shared_prefix/train.py 20 --seed 1 --lr-pulse --seconds 4900
    ;;
  score)
    export PREFIX_U=$((20000000 + SLURM_ARRAY_TASK_ID * 10000000))
    exec "$python" reproduction/shared_prefix/score_short_prefix.py prefix
    ;;
  pulse-score)
    export PREFIX_U=20000000
    exec "$python" reproduction/shared_prefix/score_short_prefix.py pulse
    ;;
esac
exit 2
