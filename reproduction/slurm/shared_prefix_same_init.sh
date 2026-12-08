#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PREFIX_U=30000000 PREFIX_DEPTH=9 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1
if [[ "$1" == train ]]; then
    export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-shared-prefix-u30-d9
    exec python reproduction/shared_prefix/train.py 0 --seed 1 --same-init --seconds 6400
fi
if [[ "$1" == score ]]; then
    export CIM_WEIGHT_DEVICE=cuda
    exec python reproduction/shared_prefix/score_same_init.py
fi
exit 2
