#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
id=${1:?Supply jsub job ID}
output=${2:?Supply a new report directory}
run="$project/runs/part1_re10k64_colmap_3dgs_v1"
deadline=$((SECONDS + 14400))
while [[ ! -s "$run/total.json" ]]; do
  if (( SECONDS >= deadline )); then
    printf 'Timed out waiting for job %s\n' "$id" >&2
    exit 1
  fi
  state=$(jjobs "$id" | awk -v id="$id" '$1 == id {print $3; exit}')
  case "$state" in
    EXIT|DONE)
      if [[ ! -s "$run/total.json" ]]; then
        printf 'Job %s ended in state %s without total.json\n' "$id" "$state" >&2
        exit 1
      fi
      ;;
  esac
  sleep 20
done
export MPLCONFIGDIR="$project/runs/deps/matplotlib"
"$project/envs/i3dgs/bin/python" "$project/scripts/part1_report.py" "$output" "$run"
