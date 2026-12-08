#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ${1:?mode required} == train ]]; then
    depths=(7 9)
    depth=${depths[${2:-${SLURM_ARRAY_TASK_ID:?}}]}
    export TORCHINDUCTOR_CACHE_DIR="/tmp/xcyle-cim-inductor-d$depth"
    export TRITON_CACHE_DIR="/tmp/xcyle-cim-triton-d$depth"
    exec python reproduction/cycle_size_paper_probe.py train "$depth"
elif [[ $1 == report ]]; then
    exec python reproduction/cycle_size_paper_probe.py report
else
    exit 2
fi
