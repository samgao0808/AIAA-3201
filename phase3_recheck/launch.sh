#!/usr/bin/env bash
set -euo pipefail
root=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase3_geometry_recheck_20261118
orig=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/xingjian/project4
old=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase3_geometry_20261117
split=$orig/runs/part2_Dl3dv-2_split_v1
base=$orig/runs/part3_Dl3dv-2_base_20261114/sparse/continued
run=$root/runs/v1
mkdir "$run"
cd "$root"
sha256sum -c sources.sha256
source "$orig/baseline/teammate/runtime_env.sh"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$old/scripts:$orig/scripts:$orig/src/i3dgs"
work=$(mktemp -d "${TMPDIR:-/tmp}/p3-recheck.XXXXXX")
trap 'rm -f -- "$work/vgg.pt" && rmdir -- "$work"' EXIT
cp "$orig/runs/deps/vgg16_features.pt" "$work/vgg.pt"
export PART2_VGG_FEATURES="$work/vgg.pt"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u scripts/prepare_split.py "$split" "$run/eval_split" --archive-audit scripts/archive_views.json
prior=$old/runs/final_v1/Dl3dv-2/priors/priors.npz
test -s "$prior"
for seed_base in 2000 3000 4000 5000; do
    pair=$run/$seed_base
    mkdir "$pair"
    for branch in depth seeded; do
        source=$base
        for round in 1 2; do
            seed=$((seed_base+round))
            model=$pair/${branch}${round}
            if [[ "$seed_base" == 2000 ]]; then
                mkdir "$model"
                previous=$old/runs/final_v1/Dl3dv-2/${branch}${round}
                ln -s "$previous/hierarchy.ply" "$previous/metadata.json" "$previous/fit.json" "$model/"
            else
                if [[ "$branch" == seeded ]]; then
                    python -u "$old/scripts/geometry_prior.py" seed "$split" "$source" "$pair/seed${round}" --priors "$prior"
                    source=$pair/seed${round}
                fi
                python -u "$old/scripts/train_geometry.py" fit "$split" "$source" "$model" --arm replay --priors "$prior" --depth-weight .05 --steps 500 --seed "$seed"
            fi
            source=$model
        done
    done
done
for seed_base in 2000 3000 4000 5000; do
    for branch in depth seeded; do
        for round in 1 2; do
            python -u "$old/scripts/eval_audited.py" "$run/eval_split" sparse "$run/$seed_base/${branch}${round}"
        done
    done
done
python -u scripts/summarize_recheck.py "$run" "$root/results"
