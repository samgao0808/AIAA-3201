#!/bin/bash
set -eo pipefail
proj=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/xingjian/project4
run=$proj/runs/truck_geometry_20261125
cd "$run"
source "$proj/baseline/teammate/runtime_env.sh"
export PYTHONPATH="$run/scripts:$proj/scripts:$proj/src/i3dgs" PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export PART2_VGG_FEATURES="$proj/runs/deps/vgg16_features.pt"
split=$proj/runs/part2_TnT-truck_split_v1
base=$proj/runs/part3_TnT-truck_base_20261114/sparse/continued
python -u scripts/geometry_prior.py priors "$split" "$base" priors
for branch in depth seeded; do
  model=$base
  for round in 1 2; do
    if [[ $branch == seeded ]]; then
      python -u scripts/geometry_prior.py seed "$split" "$model" "newpoints$round" --priors priors/priors.npz
      model="$run/newpoints$round"
    fi
    dest="$run/$branch$round"
    python -u scripts/train_geometry.py fit "$split" "$model" "$dest" --arm replay --priors priors/priors.npz --depth-weight .05 --steps 500 --seed "$((2000+round))"
    model=$dest
  done
done
for stage in depth1 depth2 seeded1 seeded2; do
 python -u scripts/eval_audited.py "$split" sparse "$run/$stage"
done
