#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project"
out=${1:?Four-method results directory}
tag=${2:-v1}
mkdir "$out/omega_evidence"
for scene in Re10k-1 Waymo-405841 Dl3dv-2; do
  run="runs/part1_${scene}_omega_3dgs_$tag"
  init="runs/part1_${scene}_omega_init_$tag"
  evidence="$out/omega_evidence/$scene"
  mkdir "$evidence"
  cp "$init/init.json" "$run/"{convergence.csv,heldout.json,pose.json,total.json,train_command.json,train_runtime.json} "$evidence/"
  cp -r "$run/heldout" "$evidence/"
done
cp runs/deps/omega416/{modelscope-files.json,LICENSE.txt} "$out/omega_evidence/"
cp logs/omega416_ranges.log "$out/omega_evidence/"
