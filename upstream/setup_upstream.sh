#!/usr/bin/env bash
# Fetch every third-party source tree at the exact commit used in the paper.
# Run from the repository root:  bash upstream/setup_upstream.sh
# Pins are recorded in provenance/upstream_versions.json (i3dgs family) and
# phase1_trial/source_versions.json (gaussian-splatting family); the two
# feed-forward initializers are pinned in scripts/part1_feedforward.py.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRC="$ROOT/src"
PATCHES="$ROOT/provenance/patches"
mkdir -p "$SRC"

# Clone a repository (if absent) and check out a pinned commit as detached HEAD.
fetch() {
  local url=$1 commit=$2 dest=$3
  if [[ ! -d "$dest/.git" ]]; then
    git clone "$url" "$dest"
  fi
  git -C "$dest" fetch --tags origin
  git -C "$dest" checkout --detach "$commit"
}

# Apply a local patch recorded under provenance/patches, failing on conflict.
apply_patch() {
  local dest=$1 patch=$2
  git -C "$dest" apply --check "$PATCHES/$patch"
  git -C "$dest" apply "$PATCHES/$patch"
}

# i3dgs: incremental Gaussian SLAM used in Part 2/3, plus the bootstrap patch
# that supports shelf bootstrap with fewer actual cameras.
fetch https://github.com/graphdeco-inria/i3dgs.git cf4d5b9762359a1d6de76fb9abf7b3dc764c1a42 "$SRC/i3dgs"
apply_patch "$SRC/i3dgs" bootstrap_variable_cameras.patch
# Submodules (Depth-Anything-V2, xfeat, glm, ALIKE) checkout at the commits
# recorded by the pinned parent, matching provenance/upstream_versions.json.
git -C "$SRC/i3dgs" submodule update --init --recursive

# MegaLoc: place recognition for keyframe selection, plus the FP16 transport patch.
fetch https://github.com/gmberton/MegaLoc.git 5fe0dd697c4a70ba3e23607f6716ab3c606b16db "$SRC/MegaLoc"
apply_patch "$SRC/MegaLoc" megaloc_half_precision.patch

# Depth Anything 3 (DA3-BASE initializer), fused-ssim loss, graphdecoviewer.
fetch https://github.com/ByteDance-Seed/Depth-Anything-3.git 40674546e40144452ec93035ac77d762f4b5d16f "$SRC/Depth-Anything-3"
fetch https://github.com/rahul-goel/fused-ssim.git a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38 "$SRC/fused-ssim"
fetch https://github.com/graphdeco-inria/graphdecoviewer.git e38ebe5b1aa663a0cb3e1f06a2383f9128ef56b4 "$SRC/graphdecoviewer"

# Feed-forward camera/geometry initializers compared in Part 1.
fetch https://github.com/facebookresearch/vggt.git a288dd0f14786c93483e45524328726ab7b1b4ce "$SRC/vggt"
fetch https://github.com/facebookresearch/vggt-omega.git 48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6 "$SRC/vggt-omega"

# Gaussian splatting optimizer used by the Part 1 trial (phase1_trial).
fetch https://github.com/graphdeco-inria/gaussian-splatting.git 54c035f7834b564019656c3e3fcc3646292f727d "$SRC/gaussian-splatting"
git -C "$SRC/gaussian-splatting" submodule update --init --recursive

echo "UPSTREAM_SOURCES_READY"
