#!/usr/bin/env bash
set -eo pipefail
CV4_PROJECT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CV4_METHOD=${1:?Specify vggt, vggt-omega or da3-base}
CV4_CHECKPOINT=${2:?Specify a local official checkpoint}
CV4_SPLIT=${3:?Specify a prepared split directory}
CV4_INIT=${4:?Specify a new initialization directory}
CV4_OUTPUT=${5:?Specify a new 3DGS run directory}
CV4_RESOLUTION=${6:?Specify the model inference resolution}
[[ "$CV4_INIT" == "$CV4_PROJECT/runs/"* && "$CV4_OUTPUT" == "$CV4_PROJECT/runs/"* ]]
if [[ "$CV4_METHOD" == da3-base ]]; then
  test -s "$CV4_CHECKPOINT/model.safetensors"
else
  test -s "$CV4_CHECKPOINT"
fi
test -f "$CV4_SPLIT/split.json"
source "$CV4_PROJECT/baseline/teammate/runtime_env.sh"
export HF_HOME="$CV4_PROJECT/runs/deps/hf-offline"
export TORCH_HOME="$CV4_PROJECT/runs/deps/torch"
export TORCH_EXTENSIONS_DIR="$CV4_PROJECT/runs/deps/torch_extensions"
export CUPY_CACHE_DIR="$CV4_PROJECT/runs/deps/cupy"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$CV4_PROJECT/src/Depth-Anything-3/src"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
"$CV4_PROJECT/envs/i3dgs/bin/python" -u "$CV4_PROJECT/scripts/part1_feedforward.py" \
  "$CV4_METHOD" "$CV4_CHECKPOINT" "$CV4_SPLIT/train" "$CV4_INIT" --resolution "$CV4_RESOLUTION"
bash "$CV4_PROJECT/scripts/part1_3dgs_job.sh" "$CV4_INIT" "$CV4_SPLIT" "$CV4_OUTPUT"
