#!/bin/bash
set -euo pipefail
d=reproduction/outputs/muon_q1/seed1
test ! -f "$d/jobs.txt"
exec > >(tee "$d/jobs.txt") 2>&1
date -Is; git rev-parse HEAD; sha256sum reproduction/u10_momentum/{train.py,replicate.*}
base=(sbatch -p gpu --qos=normal -N1 -n1 -c8 --mem=64G --gres=gpu:h100:1 --no-requeue -o "$d/slurm-%j.out")
run=(/cfs/software/slurm/session.sbatch bash reproduction/u10_momentum/replicate.sh)
cmd=("${base[@]}" -t 01:25:00 -J mu-s1-pre "${run[@]}" prefix97)
echo "${cmd[@]}"; msg=$("${cmd[@]}"); echo "$msg"
pre=${msg##* }
[[ "$pre" =~ ^[0-9]+$ ]]
for name in b95 b97; do
    cmd=("${base[@]}" -t 01:45:00 -J mu-s1-$name --dependency=afterok:$pre --kill-on-invalid-dep=yes "${run[@]}" "$name")
    echo "${cmd[@]}"; "${cmd[@]}"
done
