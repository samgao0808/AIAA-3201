#!/usr/bin/env bash
set -eo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
parent=${1:?New diagnostic run directory}
[[ "$parent" == "$project/runs/"* ]]
prereg="$project/provenance/re10k_budget_prereg_20261114.json"
"$project/envs/i3dgs/bin/python" - "$prereg" "$project" <<'PY_CHECK'
import hashlib
import json
from pathlib import Path
import sys

prereg, project = map(Path, sys.argv[1:])
for name, expected in json.loads(prereg.read_text())["input_file_sha256"].items():
    actual = hashlib.sha256((project / name).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Frozen input hash mismatch: {name}")
PY_CHECK
mkdir "$parent"
cp "$prereg" "$parent/preregistration.json"
split="$project/runs/part2_Re10k-1_split_v1"
status=0
for arm in B C; do
    if ! RE10K_BUDGET_ARM="$arm" bash "$project/scripts/part2_job.sh" "$split" full "$parent/$arm"; then
        status=1
    fi
done
for arm in B C; do
    run="$parent/$arm"
    [[ -f "$run/diagnostic.json" ]] || continue
    (
        source "$project/baseline/teammate/runtime_env.sh"
        export PYTHONDONTWRITEBYTECODE=1
        export TORCH_HOME="$run/torch"
        export HF_HOME="$project/runs/deps/part2-hf"
        export TORCH_EXTENSIONS_DIR="$run/torch_extensions"
        export CUPY_CACHE_DIR="$run/cupy"
        for checkpoint in native continued; do
            python -u "$project/scripts/part2_eval.py" "$split" full "$run/$checkpoint" \
                2> >(tee "$run/$checkpoint/evaluation_error.txt" >&2) || exit 1
        done
    ) || status=1
done
exit "$status"
