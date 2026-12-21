#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
archive="$PWD/.venv/paper-torch210.tar.zst"

if [[ ${1:?mode required} == install ]]; then
    if [[ ! -f "$archive" ]]; then
        working=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/xcyle-paper-install.XXXXXXXX")
        trap 'rm -rf -- "$working"' EXIT
        python -m pip install --no-index --no-deps --target "$working/layer" "$PWD"/.venv/paper-wheelhouse/*.whl
        PYTHONPATH="$working/layer${PYTHONPATH:+:$PYTHONPATH}" python -c \
            'import torch; assert torch.__version__ == "2.10.0+cu130" and torch.version.cuda == "13.0"; print(torch.__version__)'
        tar -C "$working/layer" -cf - . | zstd --quiet -T4 -1 -o "$working/torch.tar.zst"
        cp -- "$working/torch.tar.zst" "$archive.partial"
        mv -T -- "$archive.partial" "$archive"
    fi
    exit
fi

[[ $1 == run || $1 == first-epoch ]]
[[ -s "$archive" ]]
working=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/xcyle-paper-train.XXXXXXXX")
trap 'rm -rf -- "$working"' EXIT
tar -I zstd -xf "$archive" -C "$working"
kernel="$PWD/.venv/paper-u50-hub/hub/models--varunneal--flash-attention-3/snapshots"
kernel="$kernel/de87b9b5af06dd9984df595bef90b2eba44b181a/build/torch210-cxx11-cu130-x86_64-linux"
[[ -f "$kernel/flash_attention_3/_C.abi3.so" ]]
export PYTHONPATH="$working:$kernel${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
export CIM_WEIGHT_DEVICE=cuda
export TORCHINDUCTOR_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/xcyle-paper-u40-inductor"
export TRITON_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/xcyle-paper-u40-triton"
if [[ $1 == first-epoch ]]; then
    python reproduction/paper_u40_c5e18.py train base --first-epoch
    exit
fi
python reproduction/paper_u40_c5e18.py train base
python reproduction/paper_u40_c5e18.py score base
python reproduction/paper_u40_c5e18.py train extended
python reproduction/paper_u40_c5e18.py score extended
python reproduction/paper_u40_c5e18.py report
