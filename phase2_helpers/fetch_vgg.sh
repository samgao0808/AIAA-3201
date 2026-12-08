#!/usr/bin/env bash
set -euo pipefail
ROOT=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase2
DEST="$ROOT/cache/torch/hub/checkpoints/vgg16-397923af.pth"
if [[ ! -f "$DEST" ]]; then
  curl -fL --connect-timeout 20 --max-time 900 --retry 2 \
    https://download.pytorch.org/models/vgg16-397923af.pth -o "$DEST.part"
  HASH=$(sha256sum "$DEST.part" | cut -d' ' -f1)
  [[ "$HASH" == 397923af* ]]
  mv "$DEST.part" "$DEST"
fi
sha256sum "$DEST" > "$ROOT/logs/vgg_weight.sha256"
echo VGG_READY
