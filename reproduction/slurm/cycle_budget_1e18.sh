#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

case "${1:?mode required}" in
    train)
        index=${2:-${SLURM_ARRAY_TASK_ID:?}}
        if (( index < 15 )); then depth=$((8 + index / 5))
        elif (( index == 15 )); then depth=11
        else depth=10
        fi
        export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-inductor-d$depth"
        export TRITON_CACHE_DIR="/tmp/xcyle-cim-triton-d$depth"
        exec python reproduction/cycle_budget_1e18.py train "$index"
        ;;
    score)
        export CIM_WEIGHT_DEVICE=cuda
        exec python reproduction/cycle_budget_1e18_score.py score "${2:-${SLURM_ARRAY_TASK_ID:?}}"
        ;;
    report)
        exec python reproduction/cycle_budget_1e18_score.py report
        ;;
    *)
        exit 2
        ;;
esac
