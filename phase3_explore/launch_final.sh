#!/usr/bin/env bash
set -euo pipefail
root=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase3_explore_20261117
cd "$root"
sha256sum -c sources.sha256
bash scripts/run_experiment.sh final
${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase2/envs/i3dgs/bin/python scripts/summarize.py
