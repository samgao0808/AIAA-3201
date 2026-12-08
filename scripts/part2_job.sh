#!/usr/bin/env bash
set -eo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
split=${1:?Split directory}
mode=${2:?full or sparse}
run=${3:?New personal run directory}
[[ "$mode" == full || "$mode" == sparse ]]
[[ "$run" == "$project/runs/"* ]]
mkdir "$run"
source "$project/baseline/teammate/runtime_env.sh"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$project/src/Depth-Anything-3/src"
export TORCH_HOME="$run/torch"
export HF_HOME="$project/runs/deps/part2-hf"
export TORCH_EXTENSIONS_DIR="$run/torch_extensions"
export CUPY_CACHE_DIR="$run/cupy"
mkdir -p "$TORCH_HOME/hub/checkpoints" "$run/models/cache"
for file in xfeat.pt xfeat-lighterglue.pt; do
    ln -s "$project/cache/torch/hub/checkpoints/$file" "$TORCH_HOME/hub/checkpoints/$file"
done
ln -s "$project/cache/torch/hub/verlab_accelerated_features_main" "$TORCH_HOME/hub/verlab_accelerated_features_main"
ln -s "$project/cache/torch/hub/gmberton_MegaLoc_main" "$TORCH_HOME/hub/gmberton_MegaLoc_main"
cp "$project/src/i3dgs/models/cache/"*.pt "$run/models/cache/"
ln -s "$project/src/i3dgs/models/depth_anything_v2_vits.pth" "$run/models/depth_anything_v2_vits.pth"
ln -s "$project/src/i3dgs/submodules" "$run/submodules"
for directory in poses scene dataloaders; do
    ln -s "$project/src/i3dgs/$directory" "$run/$directory"
done
cp "$project/src/source_manifest.json" "$run/"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
if [[ -n "${RE10K_BUDGET_ARM:-}" ]]; then
    (
        cd "$run"
        PYTHONPATH="$project/src/i3dgs:$PYTHONPATH" \
            python -u "$project/scripts/part2_re10k_budget.py" -s "$split/$mode" -m "$run" \
            --viewer_mode none --test_hold -1 --num_iterations 30 \
            --da3_model_dir "$project/models/DA3-BASE" --save_keyframes --display_runtimes
    )
    exit 0
fi
python -u "$project/scripts/part2_train.py" -s "$split/$mode" -m "$run" \
  --viewer_mode none --test_hold -1 --num_iterations 30 \
  --da3_model_dir "$project/models/DA3-BASE" --save_keyframes --display_runtimes
if ! python -u "$project/scripts/part2_eval.py" "$split" "$mode" "$run" 2> >(tee "$run/evaluation_error.txt" >&2); then
    exit 1
fi
