#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
exec bash reproduction/slurm/cim_fine_select.sh --index "$SLURM_ARRAY_TASK_ID" --inference-budget 150000000 --selection-name selection_i015
