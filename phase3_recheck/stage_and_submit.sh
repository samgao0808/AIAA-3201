#!/usr/bin/env bash
set -euo pipefail
root=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase3_geometry_recheck_20261118
prior=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase3_geometry_20261117
cd "$root"
mkdir -p logs runs
if [[ -s submission.log || -e runs/v1 ]]; then
    cat submission.log 2>/dev/null || true
    exit 0
fi
source_hashes=(
    "$prior/scripts/train_geometry.py"
    "$prior/scripts/geometry_prior.py"
    "$prior/scripts/anchor_reference.py"
    "$prior/scripts/eval_audited.py"
    "$prior/runs/final_v1/Dl3dv-2/priors/priors.npz"
)
test -s "$prior/runs/final_v1/Dl3dv-2/seeded2/hierarchy.ply"
bash -n scripts/launch.sh
sha256sum scripts/*.py scripts/*.json scripts/*.sh scripts/PLAN.md "${source_hashes[@]}" > sources.sha256
bash -lc 'jsub -q gpu -n 4 -gpgpu 1 -W 60 -J p3_dl3dv_seed_recheck -o "$1/logs/recheck.%J.out" -e "$1/logs/recheck.%J.err" bash "$1/scripts/launch.sh"' bash "$root" | tee submission.log
