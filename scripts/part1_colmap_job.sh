#!/usr/bin/env bash
set -euo pipefail
CV4_PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CV4_3DGS_ENV=/hpc/home/aiaa3201_001/aiaa3201_phase1/envs/geometry_mm
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$CV4_3DGS_ENV/bin/python" -u "$CV4_PROJECT/scripts/part1_colmap.py" "$1/train" "$2"
