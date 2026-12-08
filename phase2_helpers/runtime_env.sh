#!/usr/bin/env bash
# Source this file inside a jsub GPU job.
ROOT=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase2
BASE=${AIAA3201_HPC_ROOT:-/hpc/home/aiaa3201_001}/aiaa3201_phase1
ENV="$ROOT/envs/i3dgs"
COMPILER="$BASE/envs/gcc11"
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
module purge
module load cuda-11.8
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
export CC="$COMPILER/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$COMPILER/bin/x86_64-conda-linux-gnu-g++"
export CUDAHOSTCXX="$CXX"
export PATH="$ENV/bin:$COMPILER/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:$COMPILER/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_HOME="$ROOT/cache/torch"
export HF_HOME="$ROOT/cache/huggingface"
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TORCH_EXTENSIONS_DIR="$ROOT/cache/torch_extensions"
export CUPY_CACHE_DIR="$ROOT/cache/cupy"
export MAX_JOBS=4
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8
