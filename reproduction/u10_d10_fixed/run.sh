#!/bin/bash
set -eo pipefail
source .momentum/env.sh
set -u
export PYTHONPATH="$PWD/reproduction/u10_momentum:$PYTHONPATH"
export TORCHINDUCTOR_COMPILE_THREADS=4 TORCHINDUCTOR_CPP_CACHE_PRECOMPILE_HEADERS=0 SLURM_TMPDIR="$TMPDIR"
trial=${SLURM_ARRAY_TASK_ID:-${1:-}}
echo "D10 fixed95 $trial $SLURM_JOB_ID $(date -Is) $(hostname) $(pwd)"
git rev-parse HEAD
git -C upstream rev-parse HEAD
sha256sum reproduction/u10_momentum/{train,tune}.py reproduction/u10_d10_fixed/fixed.py
python -c "import scipy, torch, numpy, triton; print(scipy.__version__,torch.__version__,numpy.__version__,triton.__version__)"
exec python reproduction/u10_d10_fixed/fixed.py "$trial"
