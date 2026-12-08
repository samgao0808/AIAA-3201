#!/usr/bin/env bash
set -eo pipefail
shopt -s nullglob
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
scene=${1:?Scene identifier}
existing=${2:?Frozen run directory with all seven models}
run=${3:?New evaluation directory}
[[ "$existing" == "$project/runs/"* ]]
[[ "$run" == "$project/runs/"* ]]
for stage in base control1 control2 direct1 direct2 weighted1 weighted2; do
    test -s "$existing/$stage/hierarchy.ply"
done
mkdir "$run"
source "$project/baseline/teammate/runtime_env.sh"
export PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME="$run/torch"
export TORCH_EXTENSIONS_DIR="$run/torch_extensions"
export CUPY_CACHE_DIR="$run/cupy"
work=$(mktemp -d "${TMPDIR:-/tmp}/p3-eval.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
cp "$project/runs/deps/vgg16_features.pt" "$work/"
export PART2_VGG_FEATURES="$work/vgg16_features.pt"
ln -s "$existing/protocol.json" "$run/protocol.json"
for gen in generation1 direct_generation2 weighted_generation2; do
    ln -s "$existing/$gen" "$run/$gen"
done
split="$project/runs/part2_${scene}_split_v1"
for stage in base control1 control2 direct1 direct2 weighted1 weighted2; do
    test -s "$existing/$stage/hierarchy.ply"
    if [[ -s "$existing/$stage/heldout.json" ]]; then
        ln -s "$existing/$stage" "$run/$stage"
        continue
    fi
    mkdir "$run/$stage"
    ln -s "$existing/$stage/hierarchy.ply" "$existing/$stage/metadata.json" "$run/$stage/"
    if [[ "$stage" != base ]]; then
        ln -s "$existing/$stage/fit.json" "$existing/$stage/"*confidence.png "$run/$stage/"
    fi
    python -u "$project/scripts/part2_eval.py" "$split" sparse "$run/$stage"
done
