# vLLM CUDA Top-K · 128 packed experts

Evidence for [the two-file routing change](https://github.com/dawel-ai/vllm/commit/276f1a1f85e049aface2b39ff065ce3bd3a9f6f5). This branch holds the measurement files separately so they stay out of the vLLM diff.

[Summary output](results.txt) · [Three-way comparison](tables/prior.csv) · [Eager controls](tables/topk.csv) · [Process order retest](tables/rotation.csv) · [Offline batches](tables/batches.csv) · [HTTP](tables/http.csv) · [Unit test output](raw/unit/) · [All aggregates](tables/summary.json)

![Small BF16 K8 graph times on B200](tables/graph.png)

The strongest result is at the operator level. In a separate Graph comparison, all 125 B200 pairs were faster than both reference implementations. The default Qwen FP8 batch tests on two H100s gained about 1%. Eager batch time increased by 0.89%. The fixed-arrival service test crossed parity between runs.

## Check the published numbers

Clone this branch or download this commit as a ZIP. With CPython 3.13 and the standard library, run from its root.

```bash
python -B verify.py
```

This replays the raw paired measurements, checks matching result digests, regenerates the tables in memory and compares them byte for byte. It also verifies `SHA256SUMS`. Run without `-O`. [plot.py](run/plot.py) writes the SVG versions of the charts from the tables. The PNGs are browser renders of those SVGs. The tables use microseconds unless noted. A replay checks these data and calculations. To make fresh measurements, follow the instructions below.

## Repeat on GPU

Use clean, separate build directories for each architecture with Linux x86-64, full CUDA 13.4.92 toolkit, driver 580.196.07, g++ 15, Rust/Cargo, libelf headers, git, curl, uv, ample disk and shared memory. The tested environment used Python 3.13.18, torch 2.14.0+cu130, Triton 3.8.0, FlashInfer 0.7.7, Transformers 5.22.2. See [B200 metadata](raw/B200/meta.json) and [H100 metadata](raw/H100/meta.json) for version, CUDA source and library digests. Transitive dependency versions and compiler environments can affect results.

[build.sh](run/build.sh) prepares independent source worktrees from the measured revisions and checks the CUDA source digests before building. The two hosts used different reference commits. Each comparison used the same revision on both sides. The H100 wheels were reused following an extension digest check. B200 used a clean stock build and incremental rebuilds. This recipe uses fresh directories for each variant and does not assume binary reproducibility.

| Device | vLLM reference | CUDA sources |
|---|---|---|
| H100 80 GB | [c389fd6](https://github.com/vllm-project/vllm/commit/c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247) | stock and proposed |
| B200 | [f3398ba](https://github.com/vllm-project/vllm/commit/f3398ba933a38206e8503d022fe57dc9b91de871) | stock, proposed, [#74535](https://github.com/vllm-project/vllm/pull/74535) |
| Second B200 | same B200 binaries | direct stock and proposed extensions only |

```bash
set -e
export PROOF="$PWD"
export ARCH=B200   # select H100 on the other host
mkdir "../run-$ARCH"
cd "../run-$ARCH"
uv venv --python 3.13.18 .venv
source .venv/bin/activate
bash "$PROOF/run/build.sh" "$ARCH"
export CUDA_VISIBLE_DEVICES=0
bash "$PROOF/run/reproduce.sh" full
python -B "$PROOF/run/readout.py" out/full > full.jsonl
if [[ $ARCH == B200 ]]; then
    bash "$PROOF/run/reproduce.sh" qa
    bash "$PROOF/run/reproduce.sh" compare
    bash "$PROOF/run/reproduce.sh" rotation
    python -B "$PROOF/run/readout.py" out/compare out/rotation > extra.jsonl
fi
```

For the second B200, copy both extracted installations with paths unchanged. In a clean directory with the same Python and torch, set `DIRECT_EXTENSION=1` and run `full` and `rotation` only. Each run writes to a fresh directory in `out`. Clear that variable when testing the normal Python wrappers. The full runner executes all arms on one GPU sequentially. A separate host is unnecessary for the crossover.

### Operator measurements

- `full` starts five sets of three resident interpreters. A and C load the identical original build, B loads the change. The workers take turns, with all six submission orders equally represented after warmup. Workers are pinned to one logical CPU per process set by default. Six shapes also run unpinned. For each shape and timing method we use 18 measured repeats, 36 on the six focused shapes, after six order-balanced warmups. [Code](run/crossover.py)
- `rotation` starts six new sets covering each interpreter startup permutation once. The 13 cases were chosen after the first run. The retest is recorded separately. The earlier 0.9024× observation in [legacy.jsonl.gz](raw/B200/legacy.jsonl.gz) used separate sequential interpreters at c389fd6, FP16 K4 T1024, with the same CUDA change. Its raw Eager median is recomputed by `verify.py`. Do not pool the three experiments.
- `compare` uses stock A, candidate B and the CUDA changes from [b449fbe](https://github.com/vllm-project/vllm/commit/b449fbee9c6afb4164b0093cb491c462c51f5d56) as C, built from the B200 reference. Only the CUDA hunk of the closed proposal was applied. It was measured for 25 unmasked shapes. All 125 input and output digest comparisons passed. `strongest` is the median of `min(A,C)/B`, paired before aggregating. `wins` counts process sets where B beats both. This comparison covers operator execution only.
- In `topk.csv` and `rotation.csv`, `ab`, `cb` and `aa` denote A/B, C/B and A/C time ratios. `bad_both` counts sets where B takes over 2% more time than both controls. `pad` means a row mask. `gap` means an extra row stride. Graph time divides CUDA events around three replays by the total number of operations. Each graph contains 64 calls for T ≤ 128 and 24 otherwise. Eager times cover 96 submissions with one final device synchronization. `op` is preallocated, `wrapper` includes the custom-op wrapper, `full` also allocates outputs, `alloc` only allocates. A `_submit` suffix excludes final synchronization. `kernel` comes from a separate 24-call profiler trace. [Analysis](run/routing.py)
- Within each process set, pair per-shape median times and take the equal-weight geometric mean of ratios. Report the median and observed min/max across process sets. Timing columns are separate medians. Dividing those columns cannot reconstruct every paired ratio. Positive time saved is `100 × (1 − 1/ratio)`. Ranges are descriptive. Shapes and repeated invocations on one host are correlated.

### Correctness

`qa` runs the differential sweep, both upstream suites, the standalone regression and a smaller Compute Sanitizer sweep. [Unit logs](raw/unit/) include the plugin warning with the local environment prefix removed. The upstream and new tests were run separately with `--noconftest`. The new test ran as a standalone file at the measured B200 base with the CUDA change applied. The submitted test has one additional blank line between import groups. The CUDA source matches the submitted code byte for byte.

For the differential run, the two original files were identical including the inputs changed before graph replay. [qa.jsonl.gz](raw/B200/qa.jsonl.gz) keeps a single copy, with an extra file label. The verifier reconstructs the original byte stream and checks it against both [SHA-256 digests](raw/unit/outputs.json). Output digests cover weights, indices and source rows. The two invalid inner strides were rejected by both. This verifies the tested cases, without implying accuracy on other models.

## Complete generation and streaming

![Wall-time changes with all five process pairs](tables/requests.png)

Use the H100 build directory. Two devices are required per engine. The original runs used two disjoint pairs on a four-H100 host, pairing Qwen with Coder and then Eager with the service. These commands run them sequentially on one pair. Model weights are downloaded separately. No MoE backend override is used. Batch prompts are synthetic, and profiles are outside timed loops.

```bash
set -e
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=0,1
hf download Qwen/Qwen3-30B-A3B-FP8 --revision d206ba732169f29bb77fbf80fc2c4b81d4d30782 --local-dir models/qwen
hf download Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 --revision dcaee4d4dfc5ee71ad501f01f530e5652438fde0 --local-dir models/coder
for task in qwen coder eager service; do
    bash "$PROOF/run/reproduce.sh" "$task"
    python -B "$PROOF/run/readout.py" "out/$task" > "$task.jsonl"
done
```

The runner sets up a fresh process for every arm and seed. The [offline harness](run/inference.py) sets TP2, EP, max length 2,432, max batched tokens 4,096, at most 32 sequences, 76% memory utilization, prefix caching off, safetensors, temperature zero and ignore EOS. Default Graph selected `FULL_AND_PIECEWISE`. The Eager comparison sets `enforce_eager=True` on both sides. Each pair uses matching prompts, checkpoint, seeds and requested token counts. The first two pairs each have three four-output-token profile windows per arm. The Graph cases use eight shapes. The Eager subset uses three and has no staggered-arrival group. Generated token digests are a check on paired inference, with no task accuracy claim.

![Top-K cumulative profile times](tables/profile.png)

Each [launch row](tables/launches.csv) is grouped by symbol, grid and block. Device time may overlap across ranks. Profiled times include instrumentation. Compare [complete generation](tables/batches.csv) separately. A shorter kernel can coincide with longer requests.

### Service protocol

The [service harness](run/http23.py) launches a new server per arm on a dynamically selected loopback port, polls health, warms it up, issues streaming completions, verifies token counts, then shuts it down. The fixed seed is 7700 plus the pair number. For example the underlying command for pair 1 is below. The harness provides the wheel path, process environment, port and model link. Use the `service` command above to run the actual paired client and server together.

```bash
export VLLM_ENABLE_V1_MULTIPROCESSING=1
python -Bu -m vllm.entrypoints.openai.api_server \
    --host 127.0.0.1 --port "$PORT" --model "$PWD/models/qwen" --served-model-name r23 \
    --tensor-parallel-size 2 --enable-expert-parallel --max-model-len 2432 \
    --max-num-batched-tokens 4096 --max-num-seqs 32 --gpu-memory-utilization 0.76 \
    --no-enable-prefix-caching --load-format safetensors --seed 7701 --disable-uvicorn-access-log
```

Four measured repetitions per server use one request, 16 requests spaced 25 ms apart and a 32-request burst in shuffled order. All use 64 input and 32 output tokens. Latency spans client submission through the complete stream. TTFT uses the first nonempty token. TPOT divides the first-to-last interval by 31. Throughput divides group output tokens by the interval from the earliest start to final completion, including arrival spacing. The P99 is a pooled nearest-rank statistic. For single requests it is the maximum of 20 observations. Detailed [process ratios](tables/http.csv) and the [per-request records](raw/H100/service.jsonl.gz) include all three workloads. Local traffic can change dynamic batching. These data do not estimate a production SLO.

The GPU scripts are extracted for this comparison from a larger harness. The wrappers arrange directories and omit unrelated experiments. The published scripts for replaying recorded measurements were run on the archived data. A fresh GPU run may differ in timing or backend selection. No checkpoint files, endpoint credentials or private host identifiers are included.
