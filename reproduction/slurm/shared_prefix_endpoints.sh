#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
phase=${1:?phase required}
case "$phase" in
    train)
        export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-pfx-endpoints-${SLURM_ARRAY_TASK_ID:?}"
        exec python reproduction/shared_prefix/multi_endpoints.py train --index "$SLURM_ARRAY_TASK_ID"
        ;;
    score|score-interior)
        export CIM_WEIGHT_DEVICE=cuda
        exec python reproduction/shared_prefix/multi_endpoints.py "$phase" --index "${SLURM_ARRAY_TASK_ID:?}"
        ;;
    full)
        exec python reproduction/shared_prefix/plot_multi_nk.py full --endpoints --workers "${SLURM_CPUS_PER_TASK:-4}"
        ;;
    progress)
        exec python reproduction/shared_prefix/plot_multi_nk.py progress --workers "${SLURM_CPUS_PER_TASK:-4}"
        ;;
    *)
        printf 'Unknown phase %s\n' "$phase" >&2
        exit 2
        ;;
esac
