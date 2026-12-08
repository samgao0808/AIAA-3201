#!/usr/bin/env bash
set -eo pipefail
CV4_PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$CV4_PROJECT/baseline/teammate/runtime_env.sh"
export TORCH_HOME="$CV4_PROJECT/runs/deps/torch"
export HF_HOME="$CV4_PROJECT/runs/deps/hf"
export TORCH_EXTENSIONS_DIR="$CV4_PROJECT/runs/deps/torch_extensions"
export CUPY_CACHE_DIR="$CV4_PROJECT/runs/deps/cupy"
export PYTHONDONTWRITEBYTECODE=1
CV4_3DGS_ENV=/hpc/home/aiaa3201_001/aiaa3201_phase1/envs/geometry_mm
export PYTHONPATH="$CV4_PROJECT/runs/deps/geometry-extra"
export LD_LIBRARY_PATH="$CV4_3DGS_ENV/lib:$LD_LIBRARY_PATH"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
"$CV4_3DGS_ENV/bin/python" -u "$CV4_PROJECT/scripts/part1_3dgs.py" "$1" "$2" "$3" "$CV4_PROJECT/runs/deps/vgg16_features.pt" "${@:4}"
