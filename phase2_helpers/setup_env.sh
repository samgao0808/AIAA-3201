#!/usr/bin/env bash
set -euo pipefail
ROOT=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase2
BASE=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase1
ENV="$ROOT/envs/i3dgs"
mkdir -p "$ROOT/logs" "$ROOT/envs"
exec > >(tee -a "$ROOT/logs/setup_env.log") 2>&1
date -Is
export MAMBA_ROOT_PREFIX="$BASE/mamba_root"
if [[ ! -x "$ENV/bin/python" ]]; then
  "$BASE/tools/bin/micromamba" create -y -p "$ENV" -c conda-forge python=3.12 pip
fi
PY="$ENV/bin/python"
"$PY" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60 --retries 2 \
  'setuptools<81' wheel packaging ninja 'numpy<2' pillow sympy==1.14.0 \
  networkx jinja2 fsspec filelock typing_extensions mpmath MarkupSafe
"$PY" -m pip install --timeout 90 --retries 2 \
  torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
"$PY" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60 --retries 2 \
  cupy-cuda11x==13.6.0 opencv-python-headless==4.10.0.84 meshio tqdm lpips addict \
  kornia joblib timm huggingface_hub safetensors einops scipy 'plyfile==1.1.2' 'numpy<2'
"$PY" -m pip freeze > "$ROOT/logs/pip_base_freeze.txt"
echo BASE_ENV_READY
