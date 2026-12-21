#!/usr/bin/env bash
# Build a private Pearl Python environment in a NEW directory; never start a worker.
set -euo pipefail
if [[ $# != 2 || ( $1 != cu13 && $1 != cu128 ) || $2 != /* || -e $2 ]]; then
    echo "Usage: bash fp8/prepare.sh {cu13|cu128} /new/absolute/path" >&2
    exit 2
fi
rev=1406165cbf74f7d90d9fbfb11ee77ebdb4968942
for tool in git uv cargo; do command -v "$tool" >/dev/null; done
export NO_PROXY='*'
unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
src=$2
mkdir -- "$src"
cd "$src"
git init -q
git remote add origin https://github.com/pearl-research-labs/pearl.git
git -c http.proxy= fetch --depth=1 origin "$rev"
git checkout -q --detach "$rev"
test "$(git rev-parse HEAD)" = "$rev"
unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
uv venv --python 3.12 .venv
py="$src/.venv/bin/python"
if [[ $1 == cu13 ]]; then
    uv sync --frozen --no-dev --package miner-base
    uv sync --frozen --no-dev --inexact --package pearl-gemm
else
    # Experimental 570-driver profile. Override packaging constraints only.
    # CUDA 13 is the pinned Pearl stack's upstream target.
    cat >.venv/overrides.txt <<'EOF'
torch==2.10.0+cu128
cuda-python>=12.8,<13
nvidia-cutlass-dsl==4.6.2
EOF
    uv pip install --python "$py" --index https://download.pytorch.org/whl/cu128 \
        --overrides .venv/overrides.txt 'quack-kernels==0.6.4' \
        'apache-tvm-ffi==0.1.11' ./pearl-blake3 ./py-pearl-mining \
        ./miner/miner-utils ./miner/pearl-gateway ./miner/miner-base ./miner/pearl-gemm
fi
"$py" -I -c 'import torch, pearl_mining, pearl_gemm, miner_base.block_submission
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
assert pearl_mining.CERT_VERSION_PLAIN_FP8 == 4'
printf 'Environment ready for offline checks: %s\n' "$py"
