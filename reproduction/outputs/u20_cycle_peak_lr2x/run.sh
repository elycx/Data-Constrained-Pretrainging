#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$PWD/reproduction/outputs/cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-inductor-d8"
export TRITON_CACHE_DIR="/tmp/xcyle-cim-triton-d8"
export PYTHONPATH="$PWD/reproduction${PYTHONPATH:+:$PYTHONPATH}"
experiment="$PWD/reproduction/outputs/u20_cycle_peak_lr2x"
exec python "$experiment/source/cim_train.py" \
    --run-id d8_B200000000000000000_s0 \
    --output-dir "$experiment/run" --cycle-peak-lr-scale 2
