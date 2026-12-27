#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:h100:1
#SBATCH --time=23:50:00
set -euo pipefail
umask 077
: "${SLURM_ARRAY_TASK_ID:?use sbatch --array=...}"
: "${SLURM_SUBMIT_DIR:?submit from the repository root}"
cd "$SLURM_SUBMIT_DIR"
if [[ $# != 5 || "$5" != "--assigned" ]]; then
  echo 'Arguments: U_M DEPTH SEED WAVE --assigned' >&2
  exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS=4 TORCHINDUCTOR_CPP_CACHE_PRECOMPILE_HEADERS=0
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
echo "Revision $(git rev-parse HEAD), Slurm job $SLURM_JOB_ID"
exec python -B src/ls10.py run --u "$1" --depth "$2" --seed "$3" --wave "$4" --index "$SLURM_ARRAY_TASK_ID" --assigned
