#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export TIKTOKEN_CACHE_DIR="$PWD/reproduction/outputs/cache/tiktoken"
export HF_HOME="$PWD/reproduction/outputs/cache/huggingface"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1
exec python reproduction/u3040/prepare.py
