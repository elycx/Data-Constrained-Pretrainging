#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export CIM_WEIGHT_DEVICE=cpu OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
exec python "$here/$1.py"
