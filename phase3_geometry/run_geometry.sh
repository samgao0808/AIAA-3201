#!/usr/bin/env bash
set -euo pipefail
project=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase3_geometry_20261117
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
    python -u "$project/scripts/anchor_reference.py" "$@"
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
    scenes=(Dl3dv-2); steps=20
else
    test -s "$project/runs/pilot_v1/passed.json"
    scenes=(Re10k-1 Waymo-405841 Dl3dv-2); steps=500
fi
for scene in "${scenes[@]}"; do
    split=$orig/runs/part2_${scene}_split_v1
    base=$orig/runs/part3_${scene}_base_20261114/sparse/continued
    output=$run/$scene
    mkdir "$output"
    python -u "$project/scripts/geometry_prior.py" priors "$split" "$base" "$output/priors"
    prior=$output/priors/priors.npz
    for branch in plain depth seeded generated; do
        source=$base
        for round in 1 2; do
            seed=$((2000+round))
            if [[ "$branch" != depth && "$branch" != plain ]]; then
                python -u "$project/scripts/geometry_prior.py" seed "$split" "$source" "$output/${branch}_seed${round}" --priors "$prior"
                source=$output/${branch}_seed${round}
            fi
            args=(); arm=replay; depth_weight=.05
            if [[ "$branch" == plain ]]; then depth_weight=0; fi
            if [[ "$branch" == generated ]]; then
                batch=$output/${branch}_generation${round}
                scene_step prepare "$split" "$source" "$batch" --seed "$seed"
                generate "$batch"
                arm=anchored; args=(--generated "$batch")
            fi
            python -u "$project/scripts/train_geometry.py" fit "$split" "$source" "$output/${branch}${round}" --arm "$arm" --priors "$prior" --depth-weight "$depth_weight" "${args[@]}" --steps "$steps" --seed "$seed"
            source=$output/${branch}${round}
        done
    done
    if [[ "$stage" == final ]]; then
        for branch in plain depth seeded generated; do
            for round in 1 2; do
                python -u "$project/scripts/eval_audited.py" "$split" sparse "$output/${branch}${round}"
            done
        done
    fi
done
python - "$run" "$steps" <<'CHECK'
import json,sys,math
from pathlib import Path
p=Path(sys.argv[1]); steps=int(sys.argv[2]); records=[]
for scene in [x for x in p.iterdir() if (x/'depth1').is_dir()]:
    primary={}
    for branch in ('plain','depth','seeded','generated'):
        for r in (1,2):
            f=json.loads((scene/f'{branch}{r}/fit.json').read_text())
            assert f['updates']==steps and f['auxiliary_count']==steps*3//10
            if r in primary: assert primary[r]==f['draws']['real']
            primary[r]=f['draws']['real']
            assert all(math.isfinite(v) for k in ('train_before','train_after') for v in f[k].values())
            if branch not in ('plain','depth'):
                sd=json.loads((scene/f'{branch}_seed{r}/seeding.json').read_text())
                assert sd['after']==sd['before']+sd['added']
                assert f['gaussian_nodes']==sd['after']
            records.append({'scene':scene.name,'branch':branch,'round':r,'nodes':f['gaussian_nodes'],'train_after':f['train_after']})
    for r in (1,2):
        gen=json.loads((scene/f'generated_generation{r}/generation.json').read_text())
        assert all(v['mean_abs_rgb_change']>0 for v in gen['views'])
(p/'passed.json').write_text(json.dumps({'passed':True,'records':records,'holdout_evaluated':steps==500},indent=2))
print('GEOMETRY_CHECKS_PASSED',p,flush=True)
CHECK
