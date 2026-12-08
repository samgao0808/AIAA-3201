#!/usr/bin/env bash
set -eo pipefail
ROOT=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase2
source "$ROOT/runtime_env.sh"
RUN="$ROOT/runs/full_displacement_relative_${JH_JOBID:-${LSB_JOBID:-$(date +%Y%m%d_%H%M%S)}}"
mkdir -p "$RUN"
echo "$RUN" > "$ROOT/logs/latest_displacement_ablation.txt"
exec > >(tee "$RUN/run.log") 2>&1
date -Is
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$ROOT"
sha256sum -c displacement_sources.sha256
cp displacement_sources.sha256 "$RUN/"
cp src/source_manifest.json "$RUN/"
cp data/re10k1/manifests/full.txt "$RUN/input_full.txt"
python -m pip freeze > "$RUN/packages.txt"
python -u "$ROOT/displacement_ablation.py" -s "$ROOT/data/re10k1/full" -m "$RUN" \
  --viewer_mode none --test_hold -1 --num_iterations 30 \
  --da3_model_dir "$ROOT/models/DA3-BASE" --save_keyframes --display_runtimes
echo DISPLACEMENT_ABLATION_FINISHED
date -Is
