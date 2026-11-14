#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$PWD/reproduction/outputs/cache/huggingface"
export TIKTOKEN_CACHE_DIR="$PWD/reproduction/outputs/cache/tiktoken"
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-inductor-${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="/tmp/xcyle-triton-${SLURM_JOB_ID}"
python -m pip freeze > reproduction/outputs/environment.txt
nvidia-smi
python reproduction/run.py check
python reproduction/run.py plan --device-batch-size 10
python reproduction/run.py train --device-batch-size 10
python reproduction/run.py score
