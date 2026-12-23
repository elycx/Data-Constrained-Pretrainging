#!/bin/bash
set -eo pipefail
source .momentum/env.sh
export OMP_NUM_THREADS=1
exec python reproduction/u10_momentum/diversity_rising.py
