#!/usr/bin/env bash
# Submit from a shell with Slurm access, or use --local inside an existing allocation.
set -euo pipefail
umask 077
case "${LS_U:-}" in
    10|20|40|80) ;;
    *) echo "Use run10.sh, run20.sh, run40.sh or run80.sh" >&2; exit 2 ;;
esac
src_key="LS${LS_U}_SOURCE"
index_key="LS${LS_U}_TORCH_INDEX"
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=4 TORCHINDUCTOR_CPP_CACHE_PRECOMPILE_HEADERS=0
export LS_DATA="${LS_DATA:-$PWD/data}" LS_RUNS="${LS_RUNS:-$PWD/runs}"
PY="${PYTHON:-python3}"
case "${1:-}" in
    --plan|--help|-h) exec "$PY" -B src/controller.py "$@" ;;
esac
if [[ ! -f upstream/train.py ]]; then
    git -c core.autocrlf=false submodule update --init --recursive
fi
if ! "$PY" -c 'import sys; sys.exit(sys.version_info[:2] != (3,12))'; then
    PY=python3.12
fi
command -v "$PY" >/dev/null || { echo "Python 3.12 required" >&2; exit 2; }
command -v zstd >/dev/null || { echo "Install the zstd CLI on submit and worker nodes" >&2; exit 2; }
# Reuse an exact environment. Only install into our own isolated venv.
if ! "$PY" -B - <<'PY'
import importlib.metadata as m, os, sys
from pathlib import Path
requirements=['requirements.txt']
if not (Path(os.environ['LS_DATA'])/('u'+os.environ['LS_U'])).exists() and not os.environ.get('LS'+os.environ['LS_U']+'_SOURCE'):
    requirements.append('prepare-requirements.txt')
for file in requirements:
    for line in Path(file).read_text().splitlines():
        if not line or line.startswith('#'): continue
        name,version=line.split('==')
        try: installed=m.version(name)
        except m.PackageNotFoundError: sys.exit(1)
        if version!=installed: sys.exit(1)
PY
then
    venv="$PWD/.venv-u${LS_U}"
    if [[ ! -x "$venv/bin/python" ]]; then "$PY" -m venv "$venv"; fi
    PY="$venv/bin/python"
    if ! "$PY" -c 'import importlib.metadata as m; assert m.version("torch")=="2.14.0+cu130"' 2>/dev/null; then
        "$PY" -m pip install --index-url "${!index_key:-https://download.pytorch.org/whl/cu130}" 'torch==2.14.0+cu130'
    fi
    "$PY" -m pip install -r requirements.txt
    if [[ ! -d "$LS_DATA/u${LS_U}" && -z "${!src_key:-}" ]]; then
        "$PY" -m pip install -r prepare-requirements.txt
    fi
    "$PY" -m pip check
fi
exec "$PY" -B src/controller.py "$@"
