#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LS_U=20
exec bash launch.sh "$@"
