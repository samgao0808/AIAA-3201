#!/usr/bin/env bash
set -eo pipefail
ROOT=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase2
source "$ROOT/runtime_env.sh"
RUN="$ROOT/runs/smoke64_${JH_JOBID:-${LSB_JOBID:-$(date +%Y%m%d_%H%M%S)}}"
mkdir -p "$RUN"
echo "$RUN" > "$ROOT/logs/latest_smoke64_run.txt"
exec > >(tee "$RUN/run.log") 2>&1
date -Is
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cp "$ROOT/logs/smoke64_input.json" "$RUN/input.json"
cp "$ROOT/src/source_manifest.json" "$RUN/source_manifest.json"
python -m pip freeze > "$RUN/packages.txt"
cd "$ROOT/src/i3dgs"
python -u "$ROOT/smoke_driver.py" -s "$ROOT/data/smoke64" -m "$RUN" \
  --viewer_mode none --test_hold -1 --num_iterations 30 \
  --da3_model_dir "$ROOT/models/DA3-BASE" --save_keyframes --display_runtimes
echo RECONSTRUCTION_PROCESS_FINISHED
date -Is
bash "$ROOT/run_followup.sh"
