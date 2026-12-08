#!/bin/bash
# Submit this script to a GPU compute node, not the login node.
set -eo pipefail
phase1_root=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase1
phase1_bundle="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
phase1_env="$phase1_root/envs/geometry_mm"
phase1_python="$phase1_env/bin/python"
phase1_toolchain="$phase1_root/envs/gcc11"
printf 'NODE: '; hostname
printf 'JOB START: '; date -Is
if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
# The inherited module list and actual PATH differed in the preflight job.
# Reset the module state within this job before loading the compiler toolkit.
module purge
module load cuda-11.8
if ! command -v nvcc >/dev/null 2>&1; then
    module show cuda-11.8 2>&1
    printf 'CUDA module loaded but nvcc is not on PATH. Stop before compiling.\n' >&2
    exit 1
fi
phase1_nvcc="$(readlink -f "$(command -v nvcc)")"
export CUDA_HOME="$(dirname "$(dirname "$phase1_nvcc")")"
export CC="$phase1_toolchain/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$phase1_toolchain/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
if [ ! -x "$CC" ] || [ ! -x "$CXX" ]; then
    printf 'Project GCC 11 toolchain missing: %s. Install gxx_linux-64=11 into this prefix first.\n' "$phase1_toolchain" >&2
    exit 1
fi
export PATH="$phase1_env/bin:$phase1_toolchain/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$phase1_toolchain/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=4
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1
printf 'CUDA_HOME: %s\n' "$CUDA_HOME"
nvcc --version
printf 'CC: %s\nCXX: %s\n' "$CC" "$CXX"
"$CC" --version | head -n 1
"$CXX" --version | head -n 1
phase1_gcc_major="$("$CC" -dumpversion | cut -d. -f1)"
if [ "$phase1_gcc_major" -lt 9 ] || [ "$phase1_gcc_major" -gt 11 ]; then
    printf 'GCC %s is outside the required range 9 through 11 for this PyTorch/CUDA combination.\n' "$phase1_gcc_major" >&2
    exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$phase1_python" -u - <<'PY'
import torch
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
assert torch.version.cuda == '11.8'
assert torch.cuda.is_available(), 'PyTorch cannot use the allocated GPU'
print('Allocated GPU:', torch.cuda.get_device_name(0))
assert torch.cuda.get_device_capability(0) == (8, 0), 'This build targets A30/A100 compute capability 8.0; adjust for another GPU'
PY

cd "$phase1_bundle/gaussian-splatting"
if "$phase1_python" -c 'import diff_gaussian_rasterization, simple_knn._C, fused_ssim'; then
    printf 'Reusing successfully compiled CUDA extensions.\n'
else
    for extension in diff-gaussian-rasterization simple-knn fused-ssim; do
        "$phase1_python" -m pip install --no-build-isolation --no-deps "./submodules/$extension"
    done
fi
"$phase1_python" -c 'import diff_gaussian_rasterization, simple_knn._C, fused_ssim; print("CUDA extensions imported successfully")'
phase1_run="$phase1_root/runs/3dgs_smoke_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$phase1_run"
cp "$phase1_bundle/source_versions.json" "$phase1_run/"
"$phase1_python" -m pip freeze > "$phase1_run/packages.txt"
printf 'MODEL DIRECTORY: %s\n' "$phase1_run"
"$phase1_python" -u "$phase1_bundle/train_wrapper.py" \
    -s "$phase1_root/data/colmap_smoke64" -m "$phase1_run" \
    --iterations 2000 --position_lr_max_steps 2000 \
    --densify_until_iter 1500 --save_iterations 2000 \
    --checkpoint_iterations 2000 --test_iterations -1 \
    --resolution 1 --disable_viewer
"$phase1_python" -u render.py -m "$phase1_run" --iteration 2000 --skip_test
"$phase1_python" -u "$phase1_bundle/summarize_3dgs.py" "$phase1_run"
printf 'SUCCESS. Model and previews: %s\n' "$phase1_run"
