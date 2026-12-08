#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
assets="$project/runs/deps/geoquery"
export OMP_NUM_THREADS=2
# A CPU queue slot can verify and compact the completed transfer.
for _ in $(seq 1 90); do
    if [[ -s "$assets/geoquery_files.json" ]]; then
        exec "$project/envs/i3dgs/bin/python" -u "$project/scripts/part3_geoquery_compact.py" "$assets"
    fi
    sleep 20
done
echo "Official GeoQuery transfer did not finish in 30 minutes" >&2
exit 1
