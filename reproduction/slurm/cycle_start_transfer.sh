#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-inductor-d8"
export TRITON_CACHE_DIR="/tmp/xcyle-cim-triton-d8"
arms=(p30_total p30_prefix p70_total p70_prefix p50_original)
case "${1:?mode required}" in
    train)
        arm=${arms[${2:-${SLURM_ARRAY_TASK_ID:?}}]}
        exec python reproduction/cycle_start_transfer.py train "$arm"
        ;;
    score|score-cpu)
        arm=${arms[${2:-${SLURM_ARRAY_TASK_ID:?}}]}
        if [[ $1 == score-cpu ]]; then
            export CIM_WEIGHT_DEVICE=cpu
        else
            export CIM_WEIGHT_DEVICE=cuda
        fi
        exec python reproduction/cycle_start_transfer_score.py score "$arm"
        ;;
    report)
        exec python reproduction/cycle_start_transfer_score.py report
        ;;
    *)
        exit 2
        ;;
esac
