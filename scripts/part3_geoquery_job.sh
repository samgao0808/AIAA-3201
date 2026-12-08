#!/usr/bin/env bash
set -eo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
scene=${1:?Scene identifier}
base=${2:?Optimized sparse checkpoint}
run=${3:?New Part 3 run directory}
stage=${4:?pilot or frozen}
[[ "$run" == "$project/runs/"* ]]
[[ "$stage" == pilot || "$stage" == frozen ]]
split="$project/runs/part2_${scene}_split_v1"
assets="$project/runs/deps/geoquery"
mkdir "$run"
test -s "$assets/inference_checkpoint.json"
test -s "$assets/inference_checkpoint_audit.json"
test -s "$assets/geoquery_inference.pt"
test -s "$assets/sd-turbo_files.json"
if [[ "$stage" == frozen ]]; then
    cp "$project/provenance/part3_geoquery_frozen.json" "$run/protocol.json"
    "$project/envs/i3dgs/bin/python" - "$run/protocol.json" "$split" "$scene" <<'PY_FROZEN'
import hashlib
import json
from pathlib import Path
import sys

protocol = json.loads(Path(sys.argv[1]).read_text())
split, scene = Path(sys.argv[2]), sys.argv[3]
assert protocol["status"] == "frozen for final evaluation"
for file, key in (("split.json", "split_sha256"), ("cameras.json", "reference_camera_sha256")):
    assert hashlib.sha256((split / file).read_bytes()).hexdigest() == protocol[key][scene]
PY_FROZEN
fi
source "$project/baseline/teammate/runtime_env.sh"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$run/hf"
export TORCH_HOME="$run/torch"
export TORCH_EXTENSIONS_DIR="$run/torch_extensions"
export CUPY_CACHE_DIR="$run/cupy"
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
work=$(mktemp -d "${TMPDIR:-/tmp}/p3-geoquery.XXXXXX")
trap 'rm -rf -- "$work"' EXIT
# Stage identical hashed assets locally once per allocation to keep model
# deserialization and repeated loads off the shared filesystem.
"$project/envs/i3dgs/bin/python" - "$assets" "$work" <<'PY_STAGE'
import hashlib
import json
from pathlib import Path
import shutil
import sys

assets, work = map(Path, sys.argv[1:])
for asset in json.loads((assets / "sd-turbo_files.json").read_text()):
    name = Path(asset["path"])
    local = work / name
    local.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(assets / name, local)
    with local.open("rb") as f:
        assert local.stat().st_size == asset["bytes"]
        assert hashlib.file_digest(f, "sha256").hexdigest() == asset["sha256"], name
PY_STAGE
cp "$assets/geoquery_inference.pt" "$work/"
"$project/envs/i3dgs/bin/python" - "$assets/inference_checkpoint.json" "$work/geoquery_inference.pt" <<'PY_VERIFY'
import hashlib
import json
from pathlib import Path
import sys

manifest, weights = map(Path, sys.argv[1:])
expected = json.loads(manifest.read_text())
with weights.open("rb") as f:
    if weights.stat().st_size != expected["compact_bytes"] or hashlib.file_digest(f, "sha256").hexdigest() != expected["compact_sha256"]:
        raise SystemExit("The staged inference checkpoint failed verification")
PY_VERIFY
# Use the exact Part 2 weights, staged once for all independent evaluations.
if [[ "$stage" == frozen ]]; then
    cp "$project/runs/deps/vgg16_features.pt" "$work/vgg16_features.pt"
    export PART2_VGG_FEATURES="$work/vgg16_features.pt"
fi
export PYTHONPATH="$project/src/i3dgs"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
scene_step() {
    python -u "$project/scripts/part3_scene.py" "$@"
}
generate() {
    local batch=$1 code=0
    PYTHONPATH="$assets/python:$assets/source/src" \
        python -u "$project/scripts/part3_geoquery.py" "$work" "$batch" || code=$?
    if [[ $code -eq 42 ]]; then
        echo "GeoQuery CUDA OOM at $batch. Retrying with attention/VAE slicing." >&2
        if [[ -d "$batch/generated" ]]; then
            mv "$batch/generated" "$batch/generated_oom_attempt"
        fi
        PYTHONPATH="$assets/python:$assets/source/src" \
            python -u "$project/scripts/part3_geoquery.py" "$work" "$batch" --slice-attention
    else
        return "$code"
    fi
}
if [[ "$stage" == pilot ]]; then
    cp "$project/provenance/part3_geoquery_protocol.json" "$run/pilot_protocol.json"
    scene_step prepare "$split" "$base" "$run/generation1" --seed 1001
    generate "$run/generation1"
    scene_step fit "$split" "$base" "$run/weighted1" --arm weighted \
        --generated "$run/generation1" --steps 20 --seed 1001
    scene_step prepare "$split" "$run/weighted1" "$run/generation2" --seed 1002
    generate "$run/generation2"
    scene_step fit "$split" "$run/weighted1" "$run/weighted2" --arm weighted \
        --generated "$run/generation2" --steps 20 --seed 1002
    scene_step prepare "$split" "$run/weighted2" "$run/post_round2" --seed 1003
    "$project/envs/i3dgs/bin/python" -u "$project/scripts/part3_verify_pilot.py" "$run" > "$run/pilot_verification.json"
    exit
fi
steps=$("$project/envs/i3dgs/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["updates_per_round"])' "$run/protocol.json")
scene_step prepare "$split" "$base" "$run/generation1" --seed 1001
generate "$run/generation1"
for arm in control direct weighted; do
    side=()
    if [[ "$arm" != control ]]; then
        side=(--generated "$run/generation1")
    fi
    scene_step fit "$split" "$base" "$run/${arm}1" --arm "$arm" "${side[@]}" --steps "$steps" --seed 1001

    if [[ "$arm" != control ]]; then
        scene_step prepare "$split" "$run/${arm}1" "$run/${arm}_generation2" --seed 1002
        generate "$run/${arm}_generation2"
        side=(--generated "$run/${arm}_generation2")
    fi
    scene_step fit "$split" "$run/${arm}1" "$run/${arm}2" --arm "$arm" "${side[@]}" --steps "$steps" --seed 1002
done
mkdir "$run/base"
ln -s "$base/metadata.json" "$base/hierarchy.ply" "$run/base/"
for model in base control1 control2 direct1 direct2 weighted1 weighted2; do
    python -u "$project/scripts/part2_eval.py" "$split" sparse "$run/$model"
done
