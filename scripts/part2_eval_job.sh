#!/usr/bin/env bash
set -eo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
split=${1:?Split directory}
mode=${2:?full or sparse}
previous=${3:?Existing model run}
run=${4:?New evaluation directory}
mkdir "$run"
for file in hierarchy.ply metadata.json geometry_sample.npz smoke_summary.json reconstruction_diagnostics.json; do
    ln -s "$previous/$file" "$run/$file"
done
source "$project/baseline/teammate/runtime_env.sh"
export PYTHONDONTWRITEBYTECODE=1
export TORCH_HOME="$run/torch"
export HF_HOME="$project/runs/deps/part2-hf"
export TORCH_EXTENSIONS_DIR="$run/torch_extensions"
export CUPY_CACHE_DIR="$run/cupy"
python -u "$project/scripts/part2_eval.py" "$split" "$mode" "$run" 2> >(tee "$run/evaluation_error.txt" >&2)
