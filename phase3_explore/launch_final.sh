#!/usr/bin/env bash
set -euo pipefail
root=/hpc/home/aiaa3201_001/aiaa3201_phase3_explore_20261117
cd "$root"
sha256sum -c sources.sha256
bash scripts/run_experiment.sh final
/hpc/home/aiaa3201_001/aiaa3201_phase2/envs/i3dgs/bin/python scripts/summarize.py
