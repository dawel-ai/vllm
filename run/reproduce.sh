#!/usr/bin/env bash
# Run from an empty Linux working directory next to the checkout. See README.
set -euo pipefail
R=$(cd "$(dirname "$0")" && pwd)
W=$PWD
export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_HOST_IP=127.0.0.1 OMP_NUM_THREADS=2
export VLLM_CACHE_ROOT="$W/cache" TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$R:$W/stock:$W/stock/tests/vllm_test_utils"
export HF_HUB_OFFLINE=1
tag=$1
dest="$W/out/$tag"
mkdir -p "$W/out"
mkdir "$dest"
use() {
    export EXPECT_ROOT="$W/bin/$1/install"
    export PYTHONPATH="$EXPECT_ROOT:$R:$W/$1:$W/$1/tests/vllm_test_utils"
    test -s "$EXPECT_ROOT/vllm/_moe_C_stable_libtorch.abi3.so"
}
case "$tag" in
   full|compare|rotation)
     if [[ $tag == rotation ]];then seqs="6 7 8 9 10 11";else seqs="1 2 3 4 5";fi
     for p in $seqs;do python -Bu "$R/crossover.py" "$dest/$p.jsonl" "$p" "$tag";done
     if [[ $tag != compare ]];then python -B "$R/routing.py" "$dest";fi
     ;;
   qa)
     for arm in stock patched;do
        use "$arm"
        python -Bu "$R/native.py" check "$dest/$arm.jsonl"
        python -m pytest -q --import-mode=importlib -o addopts= --noconftest "$arm/tests/kernels/moe/test_fused_topk.py" 2>&1 | tee "$dest/$arm.txt"
     done
     cmp "$dest/stock.jsonl" "$dest/patched.jsonl"
     python -m pytest -q --import-mode=importlib -o addopts= --noconftest "$R/test_low_half_topk.py" 2>&1 | tee "$dest/extra.txt"
     for tool in synccheck memcheck;do
        compute-sanitizer --tool "$tool" --error-exitcode 82 --log-file "$dest/$tool.txt" python -Bu "$R/native.py" san "$dest/$tool.jsonl"
     done
     ;;
   qwen|coder|eager|service)
     export ROLE=H
     model=qwen
     if [[ $tag == coder ]];then model=coder;fi
     test -s "$W/models/$model/config.json"
     mkdir "$dest/job"
     ln -s "$W/models/$model" "$dest/job/qwen"
     mode=graph
     if [[ $tag == eager ]];then mode=eager;fi
     for p in 1 2 3 4 5;do
        arms="stock patched"
        if [[ $tag == service ]];then
           case $p in 1|3|5) arms="patched stock";; esac
        else
           case $p in 2|3|5) arms="patched stock";; esac
        fi
        for arm in $arms;do
           use "$arm"
           file="$dest/$p-$arm.jsonl"
           if [[ $tag == service ]];then
              (cd "$dest/job"; python -Bu "$R/http23.py" "$file" "$p" "$arm")
           else
              (cd "$dest/job"; python -Bu "$R/inference.py" "$p" "$arm" "$file" "$mode")
           fi
        done
     done
     ;;
   *) echo "expected full, compare, rotation, qa, qwen, coder, eager or service" >&2;exit 2;;
esac
