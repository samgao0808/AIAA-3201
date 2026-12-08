#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
base=${1:?New Truck baseline run directory}
output=${2:?New Truck GeoQuery run directory}
# Require the numerical outputs of every required scene even if its shell
# wrapper reported a teardown error after the last checkpoint was scored.
for scene in Re10k-1 Waymo-405841 Dl3dv-2; do
    for stage in base control1 control2 direct1 direct2 weighted1 weighted2; do
        test -s "$project/runs/part3_${scene}_final_20261114/$stage/heldout.json"
    done
done
bash "$project/scripts/part3_sparse_base_job.sh" TnT-truck "$base" none
exec bash "$project/scripts/part3_geoquery_job.sh" TnT-truck "$base/sparse/continued" "$output" frozen
