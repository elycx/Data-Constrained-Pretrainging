#!/bin/bash
# Login-side lightweight Slurm status queries. Computation stays in the CPU jobs.
set -euo pipefail
root=reproduction/outputs/u10_branch/tune30
while true; do
    read -r controller ids < <(.venv/bin/python - <<'PY'
import json
from pathlib import Path
ledger=json.loads(Path('reproduction/outputs/u10_branch/tune30/ledger.json').read_text())
stage=list(ledger['rounds'].values())[-1]
print(stage['next'].get('id','end'),','.join(i['id'] for i in stage['new']))
PY
)
    [[ "$controller" != end ]] || break
    if [[ ! -f "$root/charges-$controller.json" ]]; then
        remaining=$(squeue -h -u "$USER" -o '%i' |grep -Fxf <(tr ',' '\n' <<< "$ids") || true)
        if [[ -z "$remaining" ]]; then
            if bash reproduction/u10_branch/tune30_control.sh freeze "$controller"; then
                { date -Iseconds; echo "bash reproduction/u10_branch/tune30_control.sh freeze $controller"; } >> "$root/jobs.txt"
            fi
        fi
    fi
    sleep 120
done
