#!/usr/bin/env bash
set -eo pipefail
CV4_PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$CV4_PROJECT/baseline/teammate/runtime_env.sh"
CV4_ENV=/hpc/home/aiaa3201_001/aiaa3201_phase1/envs/geometry_mm
export PYTHONPATH="$CV4_PROJECT/runs/deps/geometry-extra"
export LD_LIBRARY_PATH="$CV4_ENV/lib:$LD_LIBRARY_PATH"
export PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME="$CV4_PROJECT/runs/deps/torch"
export TORCH_EXTENSIONS_DIR="$CV4_PROJECT/runs/deps/torch_extensions"
export CUPY_CACHE_DIR="$CV4_PROJECT/runs/deps/cupy"
export HF_HOME="$CV4_PROJECT/runs/deps/hf"
"$CV4_ENV/bin/python" -u "$CV4_PROJECT/scripts/part1_train_camera_audit.py" "$1" "$2"
