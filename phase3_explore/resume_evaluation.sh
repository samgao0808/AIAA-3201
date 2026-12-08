#!/usr/bin/env bash
set -euo pipefail
root=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase3_explore_20261117
orig=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/xingjian/project4
source "$orig/baseline/teammate/runtime_env.sh"
export PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d "${TMPDIR:-/tmp}/anchor-eval.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
cp "$orig/runs/deps/vgg16_features.pt" "$work/vgg.pt"
export PART2_VGG_FEATURES="$work/vgg.pt"
export TORCH_EXTENSIONS_DIR="$root/runs/final_v1/torch_extensions"
export PYTHONPATH="$orig/src/i3dgs:$orig/scripts"
for arm in replay anchored appearance; do
    for round in 1 2; do
        python -u "$root/scripts/eval_audited.py" "$orig/runs/part2_TnT-truck_split_v1" sparse "$root/runs/final_v1/TnT-truck/${arm}${round}"
    done
done
python "$root/scripts/verify.py" "$root/runs/final_v1" 500
python "$root/scripts/summarize.py"
