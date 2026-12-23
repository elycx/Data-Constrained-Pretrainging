#!/bin/bash
set -eo pipefail
source .momentum/env.sh
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
exec python reproduction/u10_momentum/lag.py
