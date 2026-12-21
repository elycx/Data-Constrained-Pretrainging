#!/bin/bash
set -euo pipefail
source /cfs/software/miniconda3/etc/profile.d/conda.sh
conda activate llmenv
source .venv/bin/activate
export PYTHONPATH="$PWD/reproduction${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CIM_WEIGHT_DEVICE=cpu MPLBACKEND=Agg
echo "job=$SLURM_JOB_ID log=$PWD/slurm-$SLURM_JOB_ID.out commit=$(git rev-parse HEAD)"
echo "command=sbatch -p dev --qos=dev -N1 -n1 -c${SLURM_CPUS_PER_TASK} --mem=${SLURM_MEM_PER_NODE}M -t 00:15:00 /cfs/software/slurm/session.sbatch bash reproduction/cycle30_search/curves.sh $1"
python -V
which python
sha256sum "reproduction/cycle30_search/$1.py"
exec python "reproduction/cycle30_search/$1.py"
