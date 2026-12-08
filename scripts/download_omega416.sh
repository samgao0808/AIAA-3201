#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
directory="$project/runs/deps/omega416"
mkdir -p "$directory"
checkpoint="$directory/vggt_omega_1b_416_reproduce.pt"
size=4576703488
sha=e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896
url=https://www.modelscope.cn/models/facebook/VGGT-Omega/resolve/40b83ae0801ec4f55144a23cc85fda35c1915881/vggt_omega_1b_416_reproduce.pt
exec 9>"$directory/download.lock"
flock -w 3600 9
for attempt in {1..12}; do
    if [[ -f "$checkpoint" ]]; then
        test "$(stat -c %s "$checkpoint")" = "$size"
        printf '%s  %s\n' "$sha" "$checkpoint" | sha256sum -c
        exit 0
    fi
    if [[ -f "$checkpoint.partial" && $(stat -c %s "$checkpoint.partial") == "$size" ]]; then
        printf '%s  %s\n' "$sha" "$checkpoint.partial" | sha256sum -c
        mv "$checkpoint.partial" "$checkpoint"
        exit 0
    fi
    date -Is
    curl -fsSL --http1.1 --connect-timeout 15 --max-time 600 -C - -o "$checkpoint.partial" \
        -w 'http=%{http_code} downloaded=%{size_download} speed=%{speed_download}\n' "$url" || true
    sleep 3
done
exit 1
