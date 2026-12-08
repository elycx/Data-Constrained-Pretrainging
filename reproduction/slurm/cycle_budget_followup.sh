#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

case "${1:?mode required}" in
    train)
        index=${3:-${SLURM_ARRAY_TASK_ID:?}}
        depth=$((7 + index))
        export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-inductor-d$depth"
        export TRITON_CACHE_DIR="/tmp/xcyle-cim-triton-d$depth"
        exec python reproduction/cycle_budget_followup.py train "$depth" "${2:?arm required}"
        ;;
    score)
        index=${2:-${SLURM_ARRAY_TASK_ID:?}}
        export CIM_WEIGHT_DEVICE=cuda
        exec python reproduction/cycle_budget_followup.py score "$((7 + index))"
        ;;
    report)
        exec python reproduction/cycle_budget_followup.py report
        ;;
    *)
        exit 2
        ;;
esac
