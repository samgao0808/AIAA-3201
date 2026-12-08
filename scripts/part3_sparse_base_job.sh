#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
scene=${1:?Scene identifier}
run=${2:?New Part 3 run directory}
baseline=${3:?Existing old sparse Part 2 run or none}
[[ "$run" == "$project/runs/"* ]]
mkdir "$run"
split="$project/runs/part2_${scene}_split_v1"
"$project/envs/i3dgs/bin/python" - "$split" "$run" "$baseline" <<'PY_SETUP'
import hashlib
import json
from pathlib import Path
import sys

split, run, baseline = map(Path, sys.argv[1:])
payload = (split / "split.json").read_bytes()
manifest = json.loads(payload)
protocol = {"scene": manifest["scene"], "input_count": len(manifest["sparse"]),
            "input_image_size": manifest["image_size"], "split_sha256": hashlib.sha256(payload).hexdigest(),
            "A": {"run": str(baseline)} if baseline != Path("none") else None, "native_iteration_block": 30,
            "sparse_baseline_total_gaussian_updates": 2000, "seed": 0}
(run / "preregistration.json").write_text(json.dumps(protocol, indent=2) + "\n")
PY_SETUP
RE10K_BUDGET_ARM=S bash "$project/scripts/part2_job.sh" "$split" sparse "$run/sparse"
