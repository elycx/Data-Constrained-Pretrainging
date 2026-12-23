#!/bin/bash
set -euo pipefail
d=reproduction/outputs/muon_q1
mkdir -p "$d"
exec 9>"$d/submit.lock"
flock -n 9
test ! -e "$d/jobs.txt"
exec > >(tee -a "$d/jobs.txt") 2>&1
date -Is
git rev-parse HEAD
git -C upstream rev-parse HEAD
sha256sum reproduction/u10_momentum/{run.sh,train.py} .momentum/env.sh
base=(sbatch -p gpu --qos=normal -N1 -n1 -c8 --mem=64G --gres=gpu:h100:1 --no-requeue -o "$d/slurm-%j.out")
run=(/cfs/software/slurm/session.sbatch bash reproduction/u10_momentum/run.sh)
submit() {
    echo "$@"
    msg=$("$@")
    echo "$msg"
    job=${msg##* }
    [[ "$job" =~ ^[0-9]+$ ]]
}
submit "${base[@]}" -t 01:25:00 -J mu-prefix "${run[@]}" prefix97
prefix=$job
deps=afterok
for name in b80 b90; do
    submit "${base[@]}" -t 01:50:00 -J mu-$name --dependency=afterok:$prefix --kill-on-invalid-dep=yes "${run[@]}" "$name"
    deps=$deps:$job
done
submit sbatch -p gpu --qos=normal -N1 -n1 -c2 --mem=4G -t 00:10:00 -o "$d/slurm-%j.out" -J mu-report --dependency="$deps" --kill-on-invalid-dep=yes reproduction/u10_momentum/report.sh
