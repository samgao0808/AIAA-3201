#!/usr/bin/env bash
set -eo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
original=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/xingjian/project4
geometry=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase3_geometry_20261117
cd "$root"
source "$original/baseline/teammate/runtime_env.sh"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$geometry/scripts:$original/scripts:$original/src/i3dgs"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u "$root/render_review_clips.py" "$root/clips"

