#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONPATH="$PWD/reproduction${PYTHONPATH:+:$PYTHONPATH}"
experiment="$PWD/reproduction/outputs/u20_cycle_peak_lr2x"
exec python "$experiment/source/compare.py" --training-log "$PWD/slurm-${1:?training job ID required}.out"
