#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:?New result directory}
indoor=${2:?Indoor Omega run tag}
waymo=${3:?Waymo Omega run tag}
dl3dv=${4:?Dl3dv Omega run tag}
export MPLCONFIGDIR="$project/runs/deps/matplotlib"
r="$project/runs"
exec "$project/envs/i3dgs/bin/python" "$project/scripts/part1_report.py" "$out" \
  "$r/part1_re10k64_colmap_3dgs_v1" "$r/part1_re10k64_vggt_3dgs_v2" \
  "$r/part1_Re10k-1_omega_3dgs_$indoor" "$r/part1_re10k64_da3_3dgs_v1" \
  "$r/part1_Waymo-405841_colmap_3dgs_v1" "$r/part1_Waymo-405841_64_vggt_3dgs_v1" \
  "$r/part1_Waymo-405841_omega_3dgs_$waymo" "$r/part1_Waymo-405841_64_da3_3dgs_v1" \
  "$r/part1_Dl3dv-2_colmap_3dgs_v1" "$r/part1_Dl3dv-2_64_vggt_3dgs_v1" \
  "$r/part1_Dl3dv-2_omega_3dgs_$dl3dv" "$r/part1_Dl3dv-2_64_da3_3dgs_v1"
