#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=1
phase=${1:?expected gate, train, score, or report}
case "$phase" in
  gate)
    exec python reproduction/shared_prefix/multi_train.py gate
    ;;
  train)
    export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-prefix-multi-${SLURM_ARRAY_TASK_ID}"
    exec python reproduction/shared_prefix/multi_train.py train --index "${SLURM_ARRAY_TASK_ID:?}" --seconds 36000
    ;;
  score)
    export CIM_WEIGHT_DEVICE=cuda
    exec python reproduction/shared_prefix/multi_score.py score --index "${SLURM_ARRAY_TASK_ID:?}"
    ;;
  report)
    exec python reproduction/shared_prefix/multi_score.py report
    ;;
  *)
    echo "invalid phase: $phase" >&2
    exit 2
    ;;
esac
