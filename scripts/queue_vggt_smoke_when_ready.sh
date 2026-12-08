#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
checkpoint="$project/runs/deps/vggt-1b.pt"
exec 9>"$project/runs/deps/vggt-submit.lock"
flock -n 9
marker="$project/runs/deps/vggt-re10k64-submitted.txt"
[[ ! -e "$marker" ]]
deadline=$((SECONDS + 7200))
while [[ ! -s "$checkpoint" ]]; do
  if (( SECONDS >= deadline )); then
    printf 'Timed out waiting for verified VGGT checkpoint\n' >&2
    exit 1
  fi
  sleep 30
done
bash "$project/scripts/verify_public_vggt.sh" "$checkpoint"
jsub -q gpu -n 4 -gpgpu 1 -W 45 -J cv4_vggt_re10k64 -cwd "$project" \
  -o "$project/logs/vggt_re10k64_%J.out" -e "$project/logs/vggt_re10k64_%J.err" \
  bash "$project/scripts/part1_feedforward_job.sh" vggt "$checkpoint" \
  "$project/runs/part1_re10k64_v2" "$project/runs/part1_re10k64_vggt_v1" \
  "$project/runs/part1_re10k64_vggt_3dgs_v1" 420 | tee "$marker"
