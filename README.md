# Small CUDA moe_sum reductions · supporting measurements

This branch contains only the benchmark material for [the change](https://github.com/dawel-ai/vllm/commit/0ad856a6e20fca9a93bc782b189f85c65b177db6). The proposed vLLM diff contains the CUDA change, tests and a benchmark. The measurements here have a separate history. AI assistance from OpenAI Codex was used in developing and checking this material.

[Operator results](tables/final.csv) · [Per-shape Graph data](tables/final-graph.csv) · [Installed wheel](tables/bench-detail.csv) · [B200 follow-up](tables/envelope-summary.csv) · [Raw observations](raw/) · [Recomputed results](results.txt)

![Native CUDA operator comparison](tables/reduction.png)

The left plot compares two tiling policies against the same released implementation. Prototype used runtime K for mapped Top-16. Each plotted point pools the two widths at one local-slot count. The right panel uses a separate common decode grid. Plain and EP mean unmasked and expert-mapped inputs in a single-device microbenchmark.

![Paired model requests and layer replays](tables/requests.png)

TP in the figure means tensor parallelism with expert parallelism disabled. EP also sets tensor_parallel_size=2. Call counts come from separate four-token traces at batch sizes 1 and 16. Dots show wall time saved. Values to the left of zero are slower. The model timing measures a synchronous local batch of requests through generation. No HTTP server, queueing load, continuous batching benchmark or throughput claim is involved.

## Check the measured run without CUDA

```bash
git clone --single-branch -b codex/moe-sum-measurements https://github.com/dawel-ai/vllm.git moe-sum-results
cd moe-sum-results
python3 -B verify.py
```

Use CPython 3.13 with assertions enabled. The script verifies file hashes, recomputes the paired speedups, checks the key summary tables and compares token digests, routing records, distributed outputs and build fingerprints. Durations in raw kernel samples are microseconds per invocation. Request wall time is in ns. Request metrics are TTFT and subsequent decode time in µs per prompt. Recorded profiler kernel times are ns.

- [Original](https://github.com/vllm-project/vllm/commit/72a93161235997eabd47417a91e3c50b06b8ca52) and [patched source](https://github.com/dawel-ai/vllm/commit/0ad856a6e20fca9a93bc782b189f85c65b177db6) were built from the same snapshot. The commit was created after testing. All three changed files match the tested files by SHA-256. [Build identifiers](tables/builds.csv) include the source and loaded extension hashes. The source build version string was a local label. The build_s field records the resumed stock build and incremental patch build, so it cannot measure the cost of a clean build.
- In [H100](raw/H100/) and [B200](raw/B200/), the names `wheel`, `stock` and `release` denote the vLLM 0.35.0 binary, unmodified source compiled with identical flags, and this patch, respectively. The table name `fast` chooses the better original median per shape and process. `sham` calls stock again as an A/A control. The separate `confirm` sweep records the earlier runtime-K prototype (`prior`) and masked K=16 specialization (`fixed`). In final, `prior` is retained as a diagnostic for the before/after plot. Other tuning arms were omitted from the raw data. No measured samples were trimmed from the reported arms.
- The shape keys are tokens, hidden width, top-K, precision, interface and local slot count. `bf` and `fp` mean BF16 and FP16. `ep` is mapped int32, `i64` mapped int64, `ids` has IDs only, `plain` has neither. A slot count of −1 leaves routing uncontrolled. Positive counts and zero use fixed validity per row with shuffled positions and NaN poisoning of nonlocal slots. The first B200 ran the broad sweep and audit. A second board ran the targeted envelope sweep on a different host. Conditions overlap across files.
- The 672 primary cases include native fallbacks. Additional cases stress the policy boundary, K, alignment and masks. The 2,431-case screen oversamples targeted counterexamples. It is not a traffic-weighted estimate. Five fresh processes per operator sweep, randomized paired timing order and reversed adjacent samples. The per-case result is the median of five paired ratios. Group estimates use the geometric mean of case ratios within a process followed by the median of five process results. Ranges are extrema of those estimates. A loss over 2% means stock time divided by patch time below 1/1.02. [Individual-baseline losses](tables/final-losses.csv) and [faster-baseline losses](tables/final-fast-losses.csv) are preserved.
- [Installed benchmark CSVs](raw/bench/) contain the unrounded per-process benchmark output with loader text removed. [Unit tests](raw/unit/), [NCCL cases](raw/collective/) and [engine records](raw/requests/) were collected separately. Each model record includes the request parameters, elapsed times and a digest of every generated token ID in the batch. Per-layer observations keep route and output hashes. Unrelated projection experiments, full histograms and infrastructure logs are excluded. [Automatic EP](tables/requests.csv), [automatic TP](tables/tp-requests.csv) and [eager Triton EP](tables/triton-requests.csv) are independent comparisons. No cross-backend ratio is reported.

## Repeat on GPU

Use Linux x86-64 with Python 3.13.18, PyTorch 2.14.0+cu130, CUDA toolkit 13.4, driver 580.196.07, Triton 3.8.0, FlashInfer 0.7.7 and Transformers 5.22.2. The installed wheel and model checks used two NVLink-connected H100 80 GB GPUs, one for the microbenchmark. The SM100 comparison compiled the full CUDA translation unit on a B200. New runs can differ in clocks, cache state, compilation and latency. The scripts here extract the relevant portions of the measurement harness. They omit unrelated prototype sweeps and tuning callbacks. Use a clean directory for new measurements.

### Source trees and builds

The commands below use Bash. Run them from this evidence checkout. Place both source trees outside it. Use a fresh environment with vLLM CUDA build and test dependencies, including Rust and the development headers for libelf and libdw. The source builds used these options, a clean stock tree, and then an incremental rebuild in the same directory. Separate wheels must be extracted into separate directories.

```bash
set -euo pipefail
evidence=$PWD
work=$(mktemp -d)
base=72a93161235997eabd47417a91e3c50b06b8ca52
change=0ad856a6e20fca9a93bc782b189f85c65b177db6
git clone --filter=blob:none --single-branch -b codex/moe-sum-small-rows https://github.com/dawel-ai/vllm.git "$work/src"
git -C "$work/src" worktree add --detach "$work/base" "$base"
git -C "$work/src" checkout --detach "$change"
export VLLM_TARGET_DEVICE=cuda VLLM_USE_PRECOMPILED=0 VLLM_USE_PRECOMPILED_RUST=0
export MAX_JOBS=32 NVCC_THREADS=1 CCACHE_DISABLE=1 CMAKE_BUILD_TYPE=Release
export TORCH_CUDA_ARCH_LIST=9.0 VLLM_VERSION_OVERRIDE=0.35.1.dev0+g72a9316
export SETUPTOOLS_SCM_PRETEND_VERSION="$VLLM_VERSION_OVERRIDE"
(
  cd "$work/src"
  git switch --detach "$base"
  for arm in stock patch; do
    if [[ "$arm" == patch ]]; then git switch --detach "$change"; fi
    mkdir -p "$work/$arm"
    python -B setup.py bdist_wheel --dist-dir "$work/$arm"
    python -m zipfile -e "$work/$arm/"*.whl "$work/$arm/install"
  done
)
```

### Correctness and installed benchmark

Point Python at the wheel first, and keep the expanded test file from the patch for both runs. The [pytest wrapper](run/unit.py) uses `pytest.main` with a results collector and checks which extension the process loaded. It runs `pytest --import-mode=importlib -q tests/kernels/moe/test_moe.py -k moe_sum --disable-warnings`. [Exact output](raw/unit/pytest.txt).

```bash
mkdir -p new
activate_arm() {
  export EXPECT_ROOT="$work/$1/install"
  export PYTHONPATH="$EXPECT_ROOT:$evidence/run:$work/src:$work/src/tests/vllm_test_utils"
}
for arm in stock patch; do
  activate_arm "$arm"
  SOURCE_TREE="$work/src" python -B run/unit.py new "$arm"
done
for task in distributed benchmark; do
  for p in 1 2 3 4 5; do
    order="stock patch"
    if (( p % 2 == 0 )); then order="patch stock"; fi
    for arm in $order; do
      activate_arm "$arm"
      if [[ "$task" == distributed ]]; then
        python -B -m torch.distributed.run --standalone --nproc_per_node=2 \
          run/ep_check.py new "$arm" "$p"
      else
        python -B "$work/src/benchmarks/kernels/benchmark_moe_sum.py" \
          --tokens 1 4 8 32 128 --hidden 2048 2304 4096 8192 \
          --topk 4 6 8 9 10 16 --samples 28 --seed "$((200+p))" \
          > "new/bench-$arm-$p.csv"
      fi
    done
  done
done
```

### Local Qwen inference

The model revision and 16 synthetic inputs are fixed. The timing loop uses the first B prompts for batch B. Both arms warm each batch, then execute five repeats per batch in shuffled order, or three in the eager diagnostic. Each repeat is a complete local generation. Profile callbacks and layer captures occur after timing. Input token IDs are in [prompts.txt](run/prompts.txt). Each engine process checks the build and expert placement.

```bash
mkdir -p out new
revision=d206ba732169f29bb77fbf80fc2c4b81d4d30782
printf '%s\n' "$revision" > out/revision
hf download Qwen/Qwen3-30B-A3B-FP8 --revision "$revision" --local-dir qwen
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false NCCL_DEBUG=WARN
export OMP_NUM_THREADS=2 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_HOST_IP=127.0.0.1 VLLM_NO_USAGE_STATS=1
for mode in engine probe tp; do
  for p in 1 2 3 4 5; do
    order="stock patch"
    if (( p % 2 == 0 )); then order="patch stock"; fi
    for arm in $order; do
      activate_arm "$arm"
      python -B run/engine.py new "$arm" "$p" "$mode"
    done
  done
done
```

### Interleaved operator measurements

Use a separate environment with vLLM 0.35.0 installed and the same PyTorch version. The source worktrees are sufficient here. This harness compiles the two CUDA files with separate PyTorch operator namespaces. Each process also loads the official wheel extension. The actual timed forward paths are unmodified. The same model and weights are not needed for these single-operator measurements.

```bash
unset PYTHONPATH
python -B run/gpu.py build "$work/base" "$work/src"
# Both architectures run final. Also run large and audit on B200.
for phase in final; do
  for p in 1 2 3 4 5; do python -B run/gpu.py "$phase" "$p"; done
done
# Repeat with phase=envelope on the second B200.
```

The `large` set covers all 1,176 combinations of seven token counts from 64 through 4,096, six widths, seven K values, two precisions and two interfaces. The `audit` and `envelope` sets repeat the union of losses and controls with 64 Graph timing samples. In `envelope` small Eager rows use 80 samples of 128 launches. The original broad sweep also timed two development variants. The public rerun utility omits those variants, so the random timing order differs. Only the final patch is needed to reproduce the change.
