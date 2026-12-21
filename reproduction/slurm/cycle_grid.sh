#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="reproduction${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CIM_WEIGHT_DEVICE=cuda
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-inductor-grid"
export TRITON_CACHE_DIR="/tmp/xcyle-cim-triton-grid"
case ${1:?mode required} in
    gate) exec python -m cycle_grid.runtime gate ;;
    group) exec python -m cycle_grid.runtime group "${SLURM_ARRAY_TASK_ID:?array task required}" ;;
    watch) exec python -m cycle_grid.watch ;;
    report) exec python -m cycle_grid.report ;;
esac
