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
export RAYON_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-domain-mix-inductor
export TRITON_CACHE_DIR=/tmp/xcyle-domain-mix-triton
export CIM_WEIGHT_DEVICE=cuda
mode="$1"
shift
if [[ "$mode" == train || "$mode" == score || "$mode" == score-de-only ]]; then
  set -- --index "${SLURM_ARRAY_TASK_ID:?}"
fi
case "$mode" in
  prepare) exec "$PWD/.venv/bin/python" reproduction/domain_mixture/prepare.py ;;
  gate|train) exec "$PWD/.venv/bin/python" reproduction/domain_mixture/train.py "$mode" "$@" ;;
  score|report) exec "$PWD/.venv/bin/python" reproduction/domain_mixture/score.py "$mode" "$@" ;;
  score-de-only) exec "$PWD/.venv/bin/python" reproduction/domain_mixture/score_de_only.py score "$@" ;;
  report-de-only) exec "$PWD/.venv/bin/python" reproduction/domain_mixture/score_de_only.py report ;;
  *) exit 2 ;;
esac
