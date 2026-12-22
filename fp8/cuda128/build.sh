#!/usr/bin/env bash
# Compile only; does not query, reserve, or execute a GPU.
set -euo pipefail
cd -- "$(dirname -- "$0")"
command -v nvcc >/dev/null || { echo "CUDA 12.8 nvcc is required" >&2; exit 1; }
nvcc_version=$(nvcc --version)
if [[ $nvcc_version != *'release 12.8,'* ]]; then
    echo "CUDA 12.8 nvcc is required for the driver 570 profile" >&2
    exit 1
fi
nvcc -std=c++17 -O3 -arch=sm_120 -shared -Xcompiler -fPIC \
    -o libtominer_fp8_fold.so lottery_fold.cu
echo "Built libtominer_fp8_fold.so; GPU semantics are not validated"
