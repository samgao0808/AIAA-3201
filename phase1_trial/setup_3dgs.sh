#!/bin/bash
# Run on the login node: download Python dependencies without compiling CUDA.
set -euo pipefail
phase1_root=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase1
phase1_python="$phase1_root/envs/geometry_mm/bin/python"
mkdir -p "$phase1_root/logs" "$phase1_root/runs"
exec > >(tee -a "$phase1_root/logs/3dgs_setup.log") 2>&1
printf 'SETUP START: '; date -Is
for input in images sparse/0/cameras.bin sparse/0/images.bin sparse/0/points3D.bin; do
    if [ ! -e "$phase1_root/data/colmap_smoke64/$input" ]; then
        printf 'Missing uploaded COLMAP input: %s\n' "$input" >&2
        exit 1
    fi
done
phase1_compiler="$phase1_root/envs/gcc11"
if [ ! -x "$phase1_compiler/bin/x86_64-conda-linux-gnu-g++" ]; then
    "$phase1_root/tools/bin/micromamba" -r "$phase1_root/mamba_root" create \
        -p "$phase1_compiler" --override-channels -c conda-forge \
        'gxx_linux-64=11' -y
fi
# The compute node does not provide X11 GUI libraries; avoid overlapping cv2 builds.
"$phase1_python" -m pip uninstall -y opencv-python
"$phase1_python" -m pip install \
    numpy==1.26.4 setuptools==69.5.1 wheel==0.43.0 \
    ninja plyfile==1.1.2 tqdm opencv-python-headless==4.10.0.84 joblib 'pillow<11'
# The CUDA wheel index redirects ordinary dependencies to pythonhosted.org,
# which timed out on this cluster. Resolve those through the working mirror first.
"$phase1_python" -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    sympy mpmath networkx jinja2 fsspec MarkupSafe
# Pin the CUDA wheels explicitly; a CPU-only torch cannot compile this pipeline.
"$phase1_python" -m pip install 'torch==2.3.1+cu118' 'torchvision==0.18.1+cu118' \
    --index-url https://download.pytorch.org/whl/cu118 --timeout 60 --retries 2
"$phase1_python" -c 'import torch, torchvision; print("torch:",torch.__version__,"torchvision:",torchvision.__version__,"CUDA build:",torch.version.cuda); assert torch.version.cuda == "11.8"'
printf 'SETUP COMPLETE: '; date -Is
