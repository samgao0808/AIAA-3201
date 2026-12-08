#!/usr/bin/env bash
set -euo pipefail
CV4_PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$CV4_PROJECT/envs/i3dgs/bin/python" "$CV4_PROJECT/scripts/part1_outdoor_split.py" \
  "${CV4_PROJECT4_ZIP:-$CV4_PROJECT/data/Project4.zip}" "$@"
