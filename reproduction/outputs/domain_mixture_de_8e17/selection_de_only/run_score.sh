#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8
export CIM_WEIGHT_DEVICE=cuda
python reproduction/domain_mixture/score_de_only.py score --index "${SLURM_ARRAY_TASK_ID:?}"
