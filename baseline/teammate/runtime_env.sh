#!/usr/bin/env bash
# Source this file inside a GPU job. All locations are configurable so the
# release is portable; defaults resolve relative to the repository root.
# Override before sourcing to match a cluster layout:
#   CV4_ROOT         repository root (default: derived from this file)
#   CV4_BASE         auxiliary environment root (default: $CV4_ROOT)
#   CV4_ENV          i3dgs Python env prefix (default: $CV4_ROOT/envs/i3dgs)
#   CV4_COMPILER     compiler prefix (default: $CV4_BASE/envs/gcc11)
#   CV4_CUDA_MODULE  CUDA environment module (default: cuda-11.8; empty skips)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${CV4_ROOT:-$(cd "$HERE/../.." && pwd)}
BASE=${CV4_BASE:-$ROOT}
ENV=${CV4_ENV:-$ROOT/envs/i3dgs}
COMPILER=${CV4_COMPILER:-$BASE/envs/gcc11}
CUDA_MODULE=${CV4_CUDA_MODULE-cuda-11.8}
# Load the login-shell profile only when no module system is present, so that
# `module` becomes available where the cluster provides it through /etc/profile.
# /etc/profile is not written for `set -u`, so relax it while sourcing.
if ! type module >/dev/null 2>&1 && [[ -f /etc/profile ]]; then
  __had_u=0
  case $- in *u*) __had_u=1; set +u ;; esac
  source /etc/profile || true
  [[ $__had_u == 1 ]] && set -u
  unset __had_u
fi
# Load the CUDA module only when an environment-module system is available.
if [[ -n "$CUDA_MODULE" ]] && type module >/dev/null 2>&1; then
  module purge
  module load "$CUDA_MODULE"
fi
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
# Use the pinned compiler prefix when present; otherwise the system compiler.
if [[ -x "$COMPILER/bin/x86_64-conda-linux-gnu-gcc" ]]; then
  export CC="$COMPILER/bin/x86_64-conda-linux-gnu-gcc"
  export CXX="$COMPILER/bin/x86_64-conda-linux-gnu-g++"
  export PATH="$ENV/bin:$COMPILER/bin:$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$ENV/lib:$COMPILER/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
else
  export CC="${CC:-$(command -v gcc)}"
  export CXX="${CXX:-$(command -v g++)}"
  export PATH="$ENV/bin:$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$ENV/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi
export CUDAHOSTCXX="$CXX"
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
