# SM90 BF16 FFN decode measurements

[Proposed vLLM change](https://github.com/dawel-ai/vllm/commit/37c429908bd6f079f4e9e595c4052e0119a9af6e) · [Timed upstream revision](https://github.com/vllm-project/vllm/tree/3e9433c5c4168e9d7b0772d3d1e7ff9cff3e8a0a) · [Data](data) · [Reproduction protocol](benchmark/BENCHMARK.md)

This is an independent evidence branch. The code change reuses the existing CuTe DSL kernel for two local BF16 weight shapes. The workload is Qwen2.5-7B-Instruct at TP1, greedy decoding on a local streaming server. The default runner in our diagnostic reported `TransformersForCausalLM`, `vllm.v1.worker.gpu.model_runner` and `FULL_AND_PIECEWISE`. No explicit model implementation or GEMM backend override.

![Streaming latency](latency.png)

## Recompute without a GPU

Run these commands from the root of this branch with Python 3.11+ and GNU coreutils. The verifier uses the standard library.

```bash
sha256sum -c SHA256SUMS
python -B verify.py
```

[Expected output](results.txt) includes all measured cells represented in [the HTTP export](data/http.csv), the paired comparisons in [triplets.csv](data/triplets.csv), and [summary.csv](data/summary.csv). The export contains 6,822 request rows across 36 server launches for the reported workloads. The event times are in microseconds from a burst reference. Duration is `end_us - send_us`. The first and last events refer to tokens. Prompt and output identifiers are truncated digests for equality checks. No request text, generated token sequences, host IDs or credentials are needed for timing verification.

* A is the installed wheel. P is a separate byte-matched stock package. Their package SHA-256, excluding bytecode, was `a0920c27fe2362ff88e5d80a0f2d2b28025e08f495011d3f90205788e5c1e9f9`. F uses the same wheel with [the timed diff](benchmark/candidate.patch). Each arm has an independent cache root reused across launches. The model, dtype and inputs are held fixed within each group.
* Each group uses one physical device. Six groups per architecture use PAF, FPA, AFP, APF, FAP, PFA. The H100 campaign used one device. The earlier H200 campaign ran groups 1–3 and 4–6 on two devices in parallel, each with TP1. The H200 campaign included other diagnostics after the primary measurements. There is no pooling across campaigns.
* Within each server take the median request duration per burst, then the median over bursts. For A, P and F process medians, use `B = sqrt(A * P)`. Speed is the median of the six B/F ratios and savings the median of B−F. Displayed arm medians need not produce the paired result. Intervals are two-sided t intervals for the mean log latency ratio transformed back. Six independent restarts per arm give limited evidence about fleet variability.
* `decode1` and `decode2` are 64→128 at one and two clients, two bursts each. `short` uses five blocks of 20 different 64→1 inputs. `natural` reuses the server for 50 more after restoring CPU affinity. `primary512` is 512→1. H100 adds `five` at 5→1 and `middle` at 64→32. Multiple requests use repeated prompts. No tail latency or saturated throughput estimate.
* [Eager calls](data/eager_calls.csv) are complete offline generate calls in microseconds. Five fresh process pairs alternate AF/FA across 25 shapes. Check [per-shape results](data/eager.csv), [graph and layer diagnostics](data/mode.csv), [startup time in seconds](data/startup.csv), and [prior rotating-weight microbenchmarks](data/linear26.csv). The latter use five pairs against the faster of unmarked dispatch and direct linear, in microseconds.

![Short requests](short.png)

## Repeat on Hopper

The [pinned model](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) and Linux wheel must already be installed or downloaded. Use a clean environment on the same filesystem as the checkout with CPython 3.13.18, vLLM `0.36.0rc1.dev881+g3e9433c5c` and torch `2.14.0+cu130`. The wheel digest and driver details are in [BENCHMARK.md](benchmark/BENCHMARK.md). Run once from a fresh disposable working copy.

```bash
cd benchmark
bash benchmark.sh /absolute/path/to/Qwen2.5-7B-Instruct
```

The script runs [the server and client](benchmark/http28.py) with independent arm roots, scheduled startup order, warm-up and [CPU affinity](benchmark/place.py). It uses local model files and an ephemeral loopback port. The smaller standalone protocol omits the original offline primers and auxiliary traffic. Its first launches and autotuning choices may differ. The replay and summary were checked offline. The exported wrappers have not been rerun as a standalone GPU campaign.

### Fixed-prefix evaluation

The HTTP run includes [24 simple integer questions](data/quiz.csv) per arm after timed requests. Separately, the diagnostic compares logits at identical prefixes for the pinned WikiText-2 test slice. Use `pyarrow==21.0.0` for the dataset and reserve at least 22 GiB for stock logit files. From `benchmark/` after the HTTP run, execute the following.

```bash
bash ../accuracy/corpus.sh
bash ../accuracy/run.sh
```

The [corpus script](accuracy/corpus.sh) downloads the public test parquet at a pinned revision, checks its digest and extracts 160 windows of 256 tokens starting at token 500. [Scoring](accuracy/teacher.py) checks token IDs and feeds the same 192 labels following each 64-token prefix into both runs. The reduced driver omits preceding trace probes. [40 paired batch records](data/wiki.csv) and [aggregates](data/quality.csv) use the original scores. The `nll_e` column is the candidate's total NLL in that batch. This M=4 screen exercises the down plan. It cannot bound task accuracy at M=1 or 2. H200 has timing and continuation comparisons only.

### Tests and the additional range diagnostic

The exact measured wheel, [test patch](benchmark/tests.patch) and [candidate](benchmark/candidate.patch) are the GPU inputs. [upstream.patch](benchmark/upstream.patch) is an alternative production diff with a shorter docstring. Choose one production diff. The published tests have the same cases with import order and SPDX formatting applied by pre-commit. To reconstruct the larger validation command from `benchmark/` after the HTTP run, provide a clean `VLLM_SRC` checkout at the measured revision. Use test dependencies matching that source.

```bash
mkdir -p upstream r27/validation r28/validation r28/compilation
cp "$VLLM_SRC/tests/kernels/test_bf16_skinny_gemm.py" upstream/
cp ../checks/test_ranges27.py r27/validation/
GIT_CEILING_DIRECTORIES="$(dirname "$PWD")" git apply --no-index --directory=r28/validation -p3 tests.patch
cp ../checks/unrelated_initial.py r28/compilation/unrelated.py
export PYTHONPATH="$PWD/F"
export VLLM_CACHE_ROOT="$PWD/cache-F"
python -m pytest -q upstream/test_bf16_skinny_gemm.py r27/validation/test_ranges27.py r28/validation/test_*.py r28/compilation/unrelated.py -k 'test_skinny_gemm_plans_are_valid or test_maybe_use_skinny_gemm or test_sm90_bf16_mlp_plan or test_mlp_graph_guard or test_sm90_table_covers_measured_points or test_specialize_skinny or test_ranges27 or test_skinny_mlp_edges or test_unrelated28'
```

The first invocation intentionally retains the [original diagnostic failure](checks/unit.txt). Only the extra counting fixture failed when an unresolved runtime default reached `compile_factors`. Repeat just that diagnostic with the config resolved by its parent.

```bash
cp ../checks/unrelated_resolved.py r28/compilation/unrelated.py
python -m pytest -q r28/compilation/unrelated.py
```

[Recheck output](checks/recheck.txt) · [Range requests and calls](checks/range_calls.json). The counting backend measures compile requests and runtime invocations. It cannot measure compiler wall time. None of the extra diagnostics are part of the upstream diff.

The experiments and preparation of these materials used OpenAI Codex assistance.
