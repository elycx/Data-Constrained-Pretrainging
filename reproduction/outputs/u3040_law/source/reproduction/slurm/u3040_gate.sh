#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
for LAW_U in 30000000 40000000; do
 export LAW_U
 python reproduction/u3040/cim_train.py --gate
done
