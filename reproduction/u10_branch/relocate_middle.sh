#!/bin/bash
set -euo pipefail
case "$1" in stable|control) ;; *) exit 1;; esac
src="/cfs/homes/xcyle/project_artifacts/u10_branch/middle_stable/$1"
dst="$PWD/reproduction/outputs/u10_periodic_starts/middle_stable/storage/$1"
if [[ -L "$src" ]]; then test "$(readlink -f "$src")" = "$dst"; exit 0; fi
test -d "$src" && test -s "$src/work/restart_1.pt"
mkdir -p "$dst"
cp -a "$src/." "$dst/"
for f in work/restart.json work/restart_{0,1}.pt {val,calib}.f32.zst;do cmp "$src/$f" "$dst/$f";done
ln -s "$dst" "$src.link"
test ! -e "$src.moved"
mv "$src" "$src.moved"
mv -T "$src.link" "$src"
test "$(readlink -f "$src")" = "$dst"
echo "RELOCATED $src -> $dst"
