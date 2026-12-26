#!/bin/bash
# From benchmark/, after benchmark.sh and corpus.sh.
set -euo pipefail
test -f carry/ids.json
test -d F/vllm
test ! -e carry/A.jsonl && test ! -e carry/F.jsonl || exit 1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_HOST_IP=127.0.0.1
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH
for arm in A F; do
    (
        site=$(python -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')
        if [[ $arm == F ]]; then site=$PWD/F; fi
        export EXPECT="$site/vllm" PYTHONPATH="$site:$PWD/../accuracy"
        export VLLM_CACHE_ROOT="$PWD/cache-$arm"
        export TRITON_CACHE_DIR="$VLLM_CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$VLLM_CACHE_ROOT/inductor" CUDA_CACHE_PATH="$VLLM_CACHE_ROOT/cuda"
        python -Bu ../accuracy/run.py "$arm"
    )
done
python - <<'PY'
import json,math
record=[json.loads(x) for x in open('carry/F.jsonl')]
assert len(record)==40
total=lambda key: sum(x[key] for x in record)
n=total("tokens")
assert n==30720
a,f,kl=[total(k)/n for k in ('nll_a','nll_e','kl_sum')]
print(dict(tokens=n,delta_nll=f-a,stock_ppl=math.exp(a),patch_ppl=math.exp(f),kl=kl,changes=total("top_changes"),ties=total("ties")))
PY
