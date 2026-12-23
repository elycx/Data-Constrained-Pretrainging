#!/bin/bash
set -eo pipefail
source .momentum/env.sh
set -u
export TORCHINDUCTOR_COMPILE_THREADS=4 TORCHINDUCTOR_CPP_CACHE_PRECOMPILE_HEADERS=0 SLURM_TMPDIR="$TMPDIR"
if [[ "${1:-}" == trial* ]]; then name=$1; else printf -v name 'trial%02d' "$SLURM_ARRAY_TASK_ID"; fi
echo "$name $SLURM_JOB_ID $(date -Is) $(hostname) $(pwd)"
git rev-parse HEAD
git -C upstream rev-parse HEAD
sha256sum reproduction/u10_momentum/{train,tune}.py
exec python reproduction/u10_momentum/tune.py "$name"
