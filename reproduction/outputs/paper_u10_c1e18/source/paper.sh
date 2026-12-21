#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd /mnt/oss/user/xcyle/project
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ $1 == train ]]; then
    layer=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/xcyle-u10-210.XXXXXXXX")
    trap 'rm -rf -- "$layer"' EXIT
    tar -I zstd -xf .venv/paper-torch210.tar.zst -C "$layer"
    kernel="$PWD/.venv/paper-u50-hub/hub/models--varunneal--flash-attention-3/snapshots/de87b9b5af06dd9984df595bef90b2eba44b181a/build/torch210-cxx11-cu130-x86_64-linux"
    [[ -f "$kernel/flash_attention_3/_C.abi3.so" ]]
    export PYTHONPATH="$layer:$kernel:$PYTHONPATH" HF_HUB_OFFLINE=1
    export TORCHINDUCTOR_CACHE_DIR=/tmp/xcyle-paper-u10-inductor TRITON_CACHE_DIR=/tmp/xcyle-paper-u10-triton
fi
python "$here/paper.py" "$@"
