#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PREFIX_U=30000000 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
phase=$1
if [[ "$phase" == report ]]; then
  exec python reproduction/shared_prefix/joint_report.py
fi
task=${SLURM_ARRAY_TASK_ID:?Expected an array task}
if [[ "$phase" == baseline ]]; then
  depths=(7 7 7 11 11)
  fractions=(0 0 100 0 0)
  seeds=(0 1 0 0 1)
  export PREFIX_DEPTH=${depths[task]}
  export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-shared-prefix-u30-d${PREFIX_DEPTH}"
  exec python reproduction/shared_prefix/train.py "${fractions[task]}" --seed "${seeds[task]}" --seconds 12300
fi
depths=(7 9 11)
fractions=(0 20 40 60 80 100)
export PREFIX_DEPTH=${depths[task / 6]}
fraction=${fractions[task % 6]}
if [[ "$phase" == fork ]]; then
  export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-shared-prefix-u30-d${PREFIX_DEPTH}"
  exec python reproduction/shared_prefix/train.py "$fraction" --seconds 12300
fi
if [[ "$phase" == score ]]; then
  export CIM_WEIGHT_DEVICE=cuda
  exec python reproduction/shared_prefix/score.py "$fraction"
fi
printf 'Invalid phase %s\n' "$phase" >&2
exit 2
