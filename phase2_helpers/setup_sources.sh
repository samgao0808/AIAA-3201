#!/usr/bin/env bash
set -euo pipefail
ROOT=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase2
ENV="$ROOT/envs/i3dgs"
PY="$ENV/bin/python"
exec > >(tee -a "$ROOT/logs/setup_sources.log") 2>&1
date -Is
mkdir -p "$ROOT/src"
"$PY" -m zipfile -e "$ROOT/i3dgs_sources.zip" "$ROOT/src"
# i3dgs imports its viewer even with --viewer_mode none. Supply its shared
# libraries in this prefix, without starting an X server or opening a window.
${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase1/tools/bin/micromamba \
  -r ${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase1/mamba_root install -y -p "$ENV" -c conda-forge \
  libgl libegl xorg-libxext xorg-libx11 libxkbcommon
# Headless inference dependencies. Optional DA3 web/UI/gsplat/xformers tools
# are deliberately omitted; PyTorch SDPA is available without xformers.
"$PY" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60 --retries 2 \
  hatchling hatch-vcs trimesh imageio 'imageio-ffmpeg' requests omegaconf evo e3nn \
  'moviepy==1.0.3' 'pillow<12' pillow_heif pycolmap matplotlib scikit-learn \
  imgui-bundle PyOpenGL websockets glfw 'cuda-python<13' 'numpy<2' 'plyfile==1.1.2'
"$PY" -m pip install --no-deps --no-build-isolation \
  "$ROOT/src/Depth-Anything-3" "$ROOT/src/graphdecoviewer"
export TORCH_HOME="$ROOT/cache/torch"
mkdir -p "$TORCH_HOME/hub/checkpoints"
mkdir -p "$TORCH_HOME/hub/verlab_accelerated_features_main" "$TORCH_HOME/hub/gmberton_MegaLoc_main"
cp -a "$ROOT/src/i3dgs/submodules/xfeat/." "$TORCH_HOME/hub/verlab_accelerated_features_main/"
cp -a "$ROOT/src/MegaLoc/." "$TORCH_HOME/hub/gmberton_MegaLoc_main/"
printf 'verlab_accelerated_features\ngmberton_MegaLoc\n' > "$TORCH_HOME/hub/trusted_list"
cp "$ROOT/src/i3dgs/submodules/xfeat/weights/"*.pt "$TORCH_HOME/hub/checkpoints/"
# prepare_model_cache.py is run once fetch_models.py has finished.
"$PY" -m pip freeze > "$ROOT/logs/pip_sources_freeze.txt"
echo SOURCES_READY
