#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
models=(paper_no_k paper_k paper_k_capped paper_k_gated paper_k_capped_huber paper_exponents_k_capped)
exec .venv/bin/python -u reproduction/analysis/fit_paper_snapshot_law.py --models "${models[$SLURM_ARRAY_TASK_ID]}"
