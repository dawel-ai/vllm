#!/usr/bin/env bash
# From the exported directory, inside a clean, disposable vLLM environment.
set -euo pipefail
model=$(realpath "${1:?pass the path to a complete local Qwen2.5-7B-Instruct snapshot}")
test -e "$model/tokenizer.json"
test -e "$model/model.safetensors.index.json"
sha256sum -c SHA256SUMS
test ! -e out
mkdir out models
ln -s "$model" models/q
export LANE=0 LANES=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 VLLM_DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_HOST_IP=127.0.0.1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 VLLM_LOGGING_LEVEL=WARNING
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
export TORCH_CUDA_ARCH_LIST=9.0
unset PYTHONPATH
python -c 'import importlib.metadata as md; assert md.version("vllm") == "0.36.0rc1.dev881+g3e9433c5c"'
bash install.sh
site=$(python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
order=(none PAF FPA AFP APF FAP PFA)
for i in $(seq 1 6);do
    for j in 0 1 2;do
        (
            arm=${order[$i]:$j:1}
            if [[ $arm != A ]];then site=$PWD/$arm;fi
            export EXPECT="$site/vllm" PYTHONPATH="$site:$PWD" VLLM_CACHE_ROOT="$PWD/cache-$arm"
            export TRITON_CACHE_DIR="$VLLM_CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$VLLM_CACHE_ROOT/inductor" CUDA_CACHE_PATH="$VLLM_CACHE_ROOT/cuda"
            tag=h$i$arm
            echo "$tag"
            python -Bu http28.py "$tag" "$arm" http q "$i" >"$tag.log" 2>&1
        )
    done
done
python replay.py
