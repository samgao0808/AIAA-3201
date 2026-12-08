#!/usr/bin/env bash
set -euo pipefail
CV4_PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$CV4_PROJECT/envs/i3dgs/bin/python" "$CV4_PROJECT/scripts/part1_outdoor_split.py" \
  /hpc/home/aiaa3201_001/aiaa3201_phase1/data/Project4.zip "$@"
