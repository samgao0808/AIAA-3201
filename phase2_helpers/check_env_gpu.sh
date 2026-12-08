#!/usr/bin/env bash
set -eo pipefail
ROOT=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase2
source "$ROOT/runtime_env.sh"
date -Is
hostname
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvcc --version
"$CXX" --version | head -n 1
export TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; m,n=torch.cuda.get_device_capability(); print(f"{m}.{n}")')"
echo "CUDA architectures: $TORCH_CUDA_ARCH_LIST"
for extension in "$ROOT/src/i3dgs/submodules/diff-gaussian-rasterization" \
                 "$ROOT/src/i3dgs/submodules/simple-knn" "$ROOT/src/fused-ssim"; do
  python -m pip install --no-build-isolation --no-deps "$extension"
done
cd "$ROOT/src/i3dgs"
python "$ROOT/check_env_gpu.py"
python -m pip freeze > "$ROOT/logs/packages_verified.txt"
echo STEP2_ENVIRONMENT_VERIFIED
date -Is
