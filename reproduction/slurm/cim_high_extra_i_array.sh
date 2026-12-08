#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
exec bash reproduction/slurm/cim_high_select.sh --index "$SLURM_ARRAY_TASK_ID" --inference-budget 300000000 4800000000 --selection-name selection_extra_i
