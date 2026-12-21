#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?submit via Slurm}"
shopt -s nullglob
for f in /dev/shm/q3_{163906,163907,163909}_* /tmp/q3_{163906,163907,163909}_*; do
  if [[ -d $f && -O $f && ! -L $f ]];then ls -lh "$f";fi
done
echo "checked"
