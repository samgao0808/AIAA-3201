#!/usr/bin/env bash
# Continue steps 4-6 in the already allocated single GPU after smoke passes.
set -eo pipefail
ROOT=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase2
source "$ROOT/runtime_env.sh"
LABEL="${JH_JOBID:-${LSB_JOBID:-$(date +%Y%m%d_%H%M%S)}}"
for GROUP in full sparse; do
  RUN="$ROOT/runs/${GROUP}_${LABEL}"
  mkdir -p "$RUN"
  echo "$RUN" > "$ROOT/logs/latest_${GROUP}_run.txt"
  cp "$ROOT/src/source_manifest.json" "$RUN/source_manifest.json"
  if python -u "$ROOT/smoke_driver.py" -s "$ROOT/data/re10k1/$GROUP" -m "$RUN" \
    --viewer_mode none --test_hold -1 --num_iterations 30 \
    --da3_model_dir "$ROOT/models/DA3-BASE" --save_keyframes --display_runtimes > "$RUN/run.log" 2>&1; then
    echo "$GROUP reconstruction passed: $RUN"
    if python -u "$ROOT/evaluate_run.py" "$RUN" > "$RUN/evaluation.log" 2>&1; then
      echo "$GROUP heldout evaluation passed"
    else
      echo "$GROUP heldout evaluation failed; inspect $RUN/evaluation.log"
    fi
  else
    echo "$GROUP reconstruction failed; inspect $RUN/run.log"
  fi
done
echo FOLLOWUP_ATTEMPTS_FINISHED
