#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
phase=$1
if [[ "$phase" == report ]]; then
  exec python reproduction/shared_prefix/joint_report.py
fi
# One task per (architecture, prefix) pair.
task=${SLURM_ARRAY_TASK_ID:?Expected an array task}
depths=(7 7 7 7 11 11 11 11 7 7 11 11)
fractions=(20 40 60 80 20 40 60 80 0 100 0 100)
export PREFIX_DEPTH=${depths[task]}
fraction=${fractions[task]}
if [[ "$phase" == train ]]; then
  export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-shared-prefix-d${PREFIX_DEPTH}"
  exec python reproduction/shared_prefix/train.py "$fraction" --seconds 12400
fi
if [[ "$phase" == score ]]; then
  export CIM_WEIGHT_DEVICE=cuda
  exec python reproduction/shared_prefix/score.py "$fraction"
fi
printf 'Invalid phase %s\n' "$phase" >&2
exit 2
