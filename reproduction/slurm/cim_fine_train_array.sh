#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HF_HOME="$PWD/reproduction/outputs/cache/huggingface"
run_id=$(python -c 'import json,os;print(json.load(open("reproduction/outputs/u20_cim_fine/remaining_runs.json"))[int(os.environ["SLURM_ARRAY_TASK_ID"])]["run_id"])')
depth=${run_id%%_B*}
export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-fine-inductor-${depth}"
export TRITON_CACHE_DIR="/tmp/xcyle-cim-fine-triton-${depth}"
exec python reproduction/cim_fine/cim_train.py --run-id "$run_id"
