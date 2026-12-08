#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
tag=${1:?Validated indoor tag}
r="$project/runs/part1_Re10k-1_omega_3dgs_$tag"
"$project/envs/i3dgs/bin/python" - "$r" <<'PY'
import json
import math
from pathlib import Path
import sys

from PIL import Image

run = Path(sys.argv[1])
total = json.loads((run / "total.json").read_text())
split = json.loads((Path(total["split"]) / "split.json").read_text())
init = json.loads((Path(total["initialization"]) / "init.json").read_text())
scores = json.loads((run / "heldout.json").read_text())
if (init["method"], init["input_count"], total["iterations"], total["seed"]) != ("vggt-omega", 64, 2000, 0):
    raise ValueError("Indoor run protocol mismatch")
if split["scene"] != "Re10k-1" or sorted(init["registered"]) != sorted(split["train"]):
    raise ValueError("Indoor run has incorrect scene or training camera coverage")
if scores["test_count"] != 35 or [v["name"] for v in scores["views"]] != split["test"]:
    raise ValueError("Indoor run lacks expected heldout scores")
for view in scores["views"]:
    if not all(math.isfinite(view[k]) for k in ("psnr", "ssim", "lpips_vgg")):
        raise ValueError("Indoor run has nonfinite metrics")
    with Image.open(run / "heldout" / view["name"]) as image:
        image.load()
        if list(image.size) != split["image_size"]:
            raise ValueError("Indoor run has incorrect render size")
PY
cd "$project"
for scene in Waymo-405841 Dl3dv-2; do
  jsub -q gpu -n 4 -gpgpu 1 -W 25 -J "cv4_omega416_$scene" -cwd "$project" \
    -o "$project/logs/omega416_%J.out" -e "$project/logs/omega416_%J.err" \
    bash "$project/scripts/run_omega416.sh" "$scene" v1
done
