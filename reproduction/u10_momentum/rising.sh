#!/bin/bash
set -eo pipefail
source .momentum/env.sh
d=reproduction/outputs/muon_q1/search
src=reproduction/u10_momentum
test ! -f "$d/rising_jobs.txt"
python "$src/rising.py"
exec > >(tee "$d/rising_jobs.txt") 2>&1
date -Is; git rev-parse HEAD; sha256sum "$src"/{train.py,tune.*,rising.*,summarize.py}
cmd=(sbatch -p gpu --qos=normal -N1 -n1 -c8 --mem=64G --gres=gpu:h100:1 --no-requeue -o "$d/slurm-%A_%a.out" -t 02:25:00 -J mu-rise --array=1-7%4 /cfs/software/slurm/session.sbatch bash "$src/tune.sh")
echo "${cmd[@]}"; msg=$("${cmd[@]}"); echo "$msg"
arr=${msg##* }
[[ "$arr" =~ ^[0-9]+$ ]]
cmd=(sbatch -p gpu --qos=normal -N1 -n1 -c2 --mem=6G --no-requeue -o "$d/slurm-%j.out" -t 00:15:00 -J mu-final --dependency=afterany:$arr "$src/dispatch.sh" finish)
echo "${cmd[@]}"; "${cmd[@]}"
