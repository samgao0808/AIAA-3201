#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
scene=${1:?Scene name}
tag=${2:?Unique run tag}
case "$scene" in
  Re10k-1) split=part1_re10k64_v2 ;;
  Waymo-405841|Dl3dv-2) split="part1_${scene}_64_v2" ;;
  *) printf 'Unknown scene %s\n' "$scene" >&2; exit 2 ;;
esac
weights="$project/runs/deps/omega416/vggt_omega_1b_416_reproduce.pt"
test "$(stat -c %s "$weights")" = 4576703488
exec bash "$project/scripts/part1_feedforward_job.sh" vggt-omega "$weights" \
  "$project/runs/$split" "$project/runs/part1_${scene}_omega_init_$tag" \
  "$project/runs/part1_${scene}_omega_3dgs_$tag" 416
