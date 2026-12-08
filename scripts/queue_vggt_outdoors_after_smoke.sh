#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
smoke=${1:?Specify the completed Re10k-1 VGGT run}
checkpoint="$project/runs/deps/vggt-1b.pt"
"$project/envs/i3dgs/bin/python" - "$smoke" <<'PY'
from pathlib import Path
import json, math, sys

run = Path(sys.argv[1])
total = json.loads((run / "total.json").read_text())
split = json.loads((Path(total["split"]) / "split.json").read_text())
heldout = json.loads((run / "heldout.json").read_text())
initialization = json.loads((Path(total["initialization"]) / "init.json").read_text())
if (split["scene"], len(split["train"]), len(split["test"]), total["iterations"]) != ("Re10k-1", 64, 35, 2000):
    raise ValueError("Unexpected smoke run protocol")
if initialization["method"] != "vggt" or initialization["registered"] != sorted(split["train"]):
    raise ValueError("Unexpected initialization or camera coverage")
names = [row["name"] for row in heldout["views"]]
renders = {p.name for p in (run / "heldout").glob("*.png") if p.stat().st_size}
if names != split["test"] or renders != set(names):
    raise ValueError("Smoke result does not cover the frozen held-out list")
if not all(math.isfinite(heldout["means"][key]) for key in ("psnr", "ssim", "lpips_vgg")):
    raise ValueError("Nonfinite smoke metrics")
PY
test -s "$checkpoint"
for scene in Waymo-405841 Dl3dv-2; do
  jsub -q gpu -n 4 -gpgpu 1 -W 25 -J "cv4_vggt_${scene}" -cwd "$project" \
    -o "$project/logs/vggt_${scene}_%J.out" -e "$project/logs/vggt_${scene}_%J.err" \
    bash "$project/scripts/part1_feedforward_job.sh" vggt "$checkpoint" \
    "$project/runs/part1_${scene}_64_v2" "$project/runs/part1_${scene}_64_vggt_v1" \
    "$project/runs/part1_${scene}_64_vggt_3dgs_v1" 420
done
