#!/bin/bash
set -euo pipefail
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CIM_WEIGHT_DEVICE=cuda
read -r LAW_U local_index < <(python - "$SLURM_ARRAY_TASK_ID" <<'PY'
import csv
import sys

index = int(sys.argv[1])
with open("reproduction/plans/u3040_law/groups.csv") as source:
    group = list(csv.DictReader(source))[index]
with open(f"reproduction/outputs/u3040_law/U{group['U']}/groups.csv") as source:
    groups = list(csv.DictReader(source))
local_index, = (
    i for i, row in enumerate(groups)
    if all(row[key] == group[key] for key in ("C", "M", "depth"))
)
print(group["U"], local_index)
PY
)
export LAW_U
exec python reproduction/u3040/ensemble_select.py --index "$local_index"
