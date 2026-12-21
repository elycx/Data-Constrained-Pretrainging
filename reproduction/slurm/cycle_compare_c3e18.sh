#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CIM_WEIGHT_DEVICE=cuda
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-inductor-grid"
export TRITON_CACHE_DIR="/tmp/xcyle-cim-triton-grid"
case ${1:?mode required} in
    watch) exec python reproduction/cycle_compare_c3e18_slurm.py watch ;;
    train|score) exec python reproduction/cycle_compare_c3e18.py "$@" ;;
    *) exit 64 ;;
esac
