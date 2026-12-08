#!/usr/bin/env bash
set -euo pipefail
project=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase3_explore_20261117
orig=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/xingjian/project4
stage=${1:?pilot or final}
run=$project/runs/${stage}_v1
mkdir "$run"
assets=$orig/runs/deps/geoquery
source "$orig/baseline/teammate/runtime_env.sh"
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
"$orig/envs/i3dgs/bin/python" - "$assets" "$work" <<'PY_STAGE'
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
"$orig/envs/i3dgs/bin/python" - "$assets/inference_checkpoint.json" "$work/geoquery_inference.pt" <<'PY_VERIFY'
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
if [[ "$stage" == final ]]; then
    cp "$orig/runs/deps/vgg16_features.pt" "$work/vgg16_features.pt"
    export PART2_VGG_FEATURES="$work/vgg16_features.pt"
fi
export PYTHONPATH="$project/scripts:$orig/scripts:$orig/src/i3dgs"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
scene_step() {
    python -u "$project/scripts/part3_anchor.py" "$@"
}
generate() {
    local batch=$1 code=0
    PYTHONPATH="$assets/python:$assets/source/src" \
        python -u "$orig/scripts/part3_geoquery.py" "$work" "$batch" || code=$?
    if [[ $code -eq 42 ]]; then
        echo "GeoQuery CUDA OOM at $batch. Retrying with attention/VAE slicing." >&2
        if [[ -d "$batch/generated" ]]; then
            mv "$batch/generated" "$batch/generated_oom_attempt"
        fi
        PYTHONPATH="$assets/python:$assets/source/src" \
            python -u "$orig/scripts/part3_geoquery.py" "$work" "$batch" --slice-attention
    else
        return "$code"
    fi
}

if [[ "$stage" == pilot ]]; then
    scenes=(Dl3dv-2)
    steps=20
else
    test -s "$project/runs/pilot_v1/passed.json"
    scenes=(Re10k-1 Waymo-405841 Dl3dv-2 TnT-truck)
    steps=500
fi
for scene in "${scenes[@]}"; do
    split=$orig/runs/part2_${scene}_split_v1
    base=$orig/runs/part3_${scene}_base_20261114/sparse/continued
    previous=$orig/runs/part3_${scene}_final_20261114
    if [[ "$scene" == TnT-truck ]]; then
        split=$orig/runs/part2_TnT-truck_split_v1
        base=$orig/runs/part3_TnT-truck_base_20261114/sparse/continued
    fi
    output=$run/$scene
    mkdir "$output"
    gen1=$previous/generation1
    test -s "$gen1/generation.json"
    for arm in replay anchored appearance; do
        args=()
        if [[ "$arm" != replay ]]; then args=(--generated "$gen1"); fi
        scene_step fit "$split" "$base" "$output/${arm}1" --arm "$arm" "${args[@]}" --steps "$steps" --seed 1001
        if [[ "$arm" != replay ]]; then
            scene_step prepare "$split" "$output/${arm}1" "$output/${arm}_generation2" --seed 1002
            generate "$output/${arm}_generation2"
            args=(--generated "$output/${arm}_generation2")
        fi
        scene_step fit "$split" "$output/${arm}1" "$output/${arm}2" --arm "$arm" "${args[@]}" --steps "$steps" --seed 1002
    done
    if [[ "$stage" == final ]]; then
        for arm in replay anchored appearance; do
            for round in 1 2; do
                python -u "$orig/scripts/part2_eval.py" "$split" sparse "$output/${arm}${round}"
            done
        done
    fi
done
python - "$run" "$steps" <<'PY_CHECK'
from pathlib import Path
import json,sys,math
p=Path(sys.argv[1]); steps=int(sys.argv[2]); records=[]
for scene in [x for x in p.iterdir() if (x/'replay1').is_dir()]:
    primary={}
    for arm in ('replay','anchored','appearance'):
        for r in (1,2):
            fit=json.loads((scene/f'{arm}{r}'/'fit.json').read_text())
            assert sum(fit['draws']['real'].values())==steps
            assert fit['auxiliary_count']==steps*3//10
            assert all(math.isfinite(v) for key in ('train_before','train_after') for v in fit[key].values())
            assert max(fit['mean_absolute_xyz_change'],fit['mean_absolute_dc_change'])>0
            if r in primary: assert primary[r]==fit['draws']['real']
            primary[r]=fit['draws']['real']
            records.append({'scene':scene.name,'arm':arm,'round':r,'train_before':fit['train_before'],'train_after':fit['train_after']})
        if arm!='replay':
            g=json.loads((scene/f'{arm}_generation2'/'generation.json').read_text())
            assert all(v['mean_abs_rgb_change']>0 for v in g['views'])
(p/'passed.json').write_text(json.dumps({'success':True,'records':records,'holdout_evaluated':steps==500},indent=2))
print('ALL_CHECKS_PASSED',p,flush=True)
PY_CHECK
