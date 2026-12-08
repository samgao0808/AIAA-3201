#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
partial="$project/runs/deps/vggt-1b.pt.partial"
final="$project/runs/deps/vggt-1b.pt"
url=https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt
exec 9>"$project/runs/deps/vggt-download.lock"
flock -n 9
if [[ -e "$final" ]]; then
  bash "$project/scripts/verify_public_vggt.sh" "$final"
  exit
fi
for attempt in {1..90}; do
  date -Is
  if [[ -e "$partial" ]] && [[ $(stat -c %s "$partial") == 5026874952 ]]; then
    bash "$project/scripts/verify_public_vggt.sh" "$partial"
    mv "$partial" "$final"
    exit
  fi
  curl -sSfL --http1.1 --connect-timeout 15 --max-time 600 -C - \
    -o "$partial" -w 'http=%{http_code} bytes=%{size_download} speed=%{speed_download}\n' "$url" || true
  sleep 3
done
exit 1
