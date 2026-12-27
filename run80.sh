#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LS_U=80
exec bash launch.sh "$@"
