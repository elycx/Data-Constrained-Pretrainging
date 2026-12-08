#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME="$PWD/reproduction/outputs/cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-inductor-d8"
export TRITON_CACHE_DIR="/tmp/xcyle-cim-triton-d8"
export PYTHONPATH="$PWD/reproduction${PYTHONPATH:+:$PYTHONPATH}"
experiment="$PWD/reproduction/outputs/u20_c5e17_cycle_peak"
phases=(original peak_1p2 peak_1p4)
mode=${1:?mode required}
case "$mode" in
    prefix)
        exec python "$experiment/source/train.py" prefix
        ;;
    branch)
        phase=${phases[${2:-${SLURM_ARRAY_TASK_ID:?}}]}
        exec python "$experiment/source/train.py" "$phase"
        ;;
    fit|fit-cpu)
        phase=${phases[${2:-${SLURM_ARRAY_TASK_ID:?}}]}
        if [[ $mode == fit ]]; then
            export CIM_WEIGHT_DEVICE=cuda
        else
            export CIM_WEIGHT_DEVICE=cpu
        fi
        exec python "$experiment/source/fit.py" "$phase"
        ;;
    report)
        exec python "$experiment/source/report.py"
        ;;
    *)
        exit 2
        ;;
esac
