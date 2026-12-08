#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
conda_init=/cfs/software/miniconda3/etc/profile.d/conda.sh
if [[ -r "$conda_init" ]]; then
  source "$conda_init"
  conda activate llmenv
fi
python="$PWD/.venv/bin/python"
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
if [[ "$1" == report ]]; then
  exec "$python" reproduction/shared_prefix/plot_nk.py report
fi
sizes=(20000000 20000000 30000000 30000000)
depths=(7 11 7 11)
task=${SLURM_ARRAY_TASK_ID:?Expected an array task}
export PREFIX_U=${sizes[task]} PREFIX_DEPTH=${depths[task]}
case "$1" in
  train)
    export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-prefix-nk-short-u${PREFIX_U}-d${PREFIX_DEPTH}"
    exec "$python" reproduction/shared_prefix/train.py 10 --seconds 12400
    ;;
  score)
    export CIM_WEIGHT_DEVICE=cpu OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
    exec "$python" reproduction/shared_prefix/plot_nk.py score
    ;;
esac
exit 2
