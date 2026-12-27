#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${SLURM_ARRAY_TASK_ID:?missing Slurm array index}"
: "${LS_RUNS:?missing shared output path}"
: "${LS_DATA:?missing shared input path}"
export HF_HUB_OFFLINE=1
export LS_U="$3"
echo "U${LS_U} job $SLURM_JOB_ID, wave $2, task $SLURM_ARRAY_TASK_ID"
exec "$1" -B src/ls10.py run --u "$LS_U" --seed 0 --wave "$2" --index "$SLURM_ARRAY_TASK_ID" --assigned
