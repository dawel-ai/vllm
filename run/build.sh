#!/usr/bin/env bash
# Use a fresh Linux build directory on each architecture, with an activated Python 3.13.18 venv.
set -euo pipefail
W=$PWD
R=$(cd "$(dirname "$0")" && pwd)
case "$1" in
    H100) base=c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247; arch=9.0; arms="stock patched";;
    B200) base=f3398ba933a38206e8503d022fe57dc9b91de871; arch=10.0; arms="stock patched prior";;
    *) echo 'specify H100 or B200' >&2;exit 1;;
esac
change=276f1a1f85e049aface2b39ff065ce3bd3a9f6f5
target=csrc/moe/topk_softmax_kernels.cu
test ! -d bin
mkdir -p bin
git init -q source
git -C source fetch --depth=1 https://github.com/vllm-project/vllm.git "$base"
git -C source fetch --depth=2 https://github.com/dawel-ai/vllm.git "$change"
git -C source diff "$change^" "$change" > my.diff
if [[ $1 == B200 ]];then
    curl -fsSL --retry 3 https://github.com/vllm-project/vllm/pull/74535.diff -o prior.diff
    echo 'e955617091ab3ce43d449a86a93227d45852f2baf0db2263e1b6b62a4a0cfbf6  prior.diff' | sha256sum -c -
fi
for arm in $arms;do
    git -C source worktree add --detach "$W/$arm" "$base"
    case $arm in
        patched) git -C patched apply "$W/my.diff" ;;
        prior) git -C prior apply --include="$target" "$W/prior.diff" ;;
    esac
    python - "$arm" "$target" "$R/../raw/$1/meta.json" <<'PY'
from pathlib import Path
import hashlib,json,sys
arm,target,f=sys.argv[1:]
expected=json.load(open(f))['builds'][{'prior':'altBuild'}.get(arm,arm)]['source']
actual=hashlib.sha256((Path(arm)/target).read_bytes()).hexdigest()
assert actual==expected,(actual,expected)
print(arm,'CUDA source verified',actual)
PY
done
export TORCH_CUDA_ARCH_LIST=$arch VLLM_TARGET_DEVICE=cuda
export VLLM_USE_PRECOMPILED=0 VLLM_USE_PRECOMPILED_RUST=0 CCACHE_DISABLE=1
export CMAKE_BUILD_TYPE=Release NVCC_THREADS=1 MAX_JOBS="${MAX_JOBS:-16}"
export VLLM_VERSION_OVERRIDE="0.35.1.dev0+g${base:0:7}"
export SETUPTOOLS_SCM_PRETEND_VERSION="$VLLM_VERSION_OVERRIDE"
uv pip install -r stock/requirements/build/cuda.txt -r stock/requirements/cuda.txt \
    pytest pytest-asyncio pytest-forked pytest-timeout tblib expecttest pytest-mock \
    'transformers==5.22.2' 'cmake==4.2.3' 'numpy==2.3.5' 'torch==2.14.0' 'flashinfer-python==0.7.7'
python -c 'import torch;print(torch.__version__, torch.version.cuda);assert torch.cuda.is_available()'
for arm in $arms;do
    mkdir -p "bin/$arm"
    (cd "$arm";python setup.py bdist_wheel --dist-dir "$W/bin/$arm")
    python -m zipfile -e bin/"$arm"/*.whl "bin/$arm/install"
    sha256sum "bin/$arm/install/vllm/_moe_C_stable_libtorch.abi3.so"
done
