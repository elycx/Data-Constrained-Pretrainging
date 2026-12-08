#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME="$PWD/reproduction/outputs/cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-inductor-d8"
export TRITON_CACHE_DIR="/tmp/xcyle-cim-triton-d8"
sweep="$PWD/reproduction/outputs/u20_c5e17_cycle_peak"
experiment="$sweep/two_epoch_ensemble"
export PYTHONPATH="$sweep/source:$PWD/reproduction${PYTHONPATH:+:$PYTHONPATH}"
case "${1:?mode required}" in
    train)
        exec python "$experiment/source/train_two_epoch.py" "${2:-${SLURM_ARRAY_TASK_ID:?}}"
        ;;
    fit)
        export CIM_WEIGHT_DEVICE=cpu
        exec python "$experiment/source/fit_two_epoch.py" "${2:-${SLURM_ARRAY_TASK_ID:?}}"
        ;;
    report)
        exec python "$experiment/source/report_two_epoch.py" "${@:2}"
        ;;
    *)
        exit 2
        ;;
esac
