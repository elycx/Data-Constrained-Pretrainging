#!/bin/bash
set -eo pipefail
source .momentum/env.sh
export PYTHONPATH="$PWD/reproduction/u10_momentum:$PYTHONPATH"
set -u
export TORCHINDUCTOR_COMPILE_THREADS=4
export TORCHINDUCTOR_CPP_CACHE_PRECOMPILE_HEADERS=0
export SLURM_TMPDIR="$TMPDIR"
echo "job=$SLURM_JOB_ID time=$(date -Is) $(hostname) $(pwd)"
git rev-parse HEAD
git -C upstream rev-parse HEAD
sha256sum reproduction/u10_zero_scan/scan.py
python -c "import scipy, torch, numpy, triton; print(scipy.__version__,torch.__version__,numpy.__version__,triton.__version__)"
exec python reproduction/u10_zero_scan/scan.py "$SLURM_ARRAY_TASK_ID"
