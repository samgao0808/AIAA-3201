#!/usr/bin/env bash
set -eo pipefail
ROOT=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase2
source "$ROOT/runtime_env.sh"
date -Is
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$ROOT/src/i3dgs"
python "$ROOT/check_env_gpu.py"
python -m pip freeze > "$ROOT/logs/packages_verified.txt"
echo STEP2_ENVIRONMENT_VERIFIED
date -Is
