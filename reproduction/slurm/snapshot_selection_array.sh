#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
case_names=(b32_p0 b32_p8 b32_p16 b32_p20 b32_p24 b32_p28 b32_p32 b64_p40 b64_p48 b64_p56 b64_p64)
exec bash reproduction/slurm/snapshot_selection.sh "${case_names[$SLURM_ARRAY_TASK_ID]}"
