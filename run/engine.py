# SPDX-License-Identifier: Apache-2.0
"""One fresh dual-GPU vLLM instance per arm. Automatic backend for engine. A separate Triton EP diagnostic uses both builds."""

import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path


def main(dest, arm, p, mode):
    import sum_workers as workers
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    assert Path(vllm.__file__).resolve().is_relative_to(Path(os.environ["EXPECT_ROOT"]))
    path = dest / f"{mode}-{p}-{arm}.jsonl"

    def save(kind, **meta):
        with path.open("a") as f:
            print(
                json.dumps(
                    dict(kind=kind, **meta), separators=(",", ":"), allow_nan=False
                ),
                file=f,
            )

    prompts = json.loads(Path(__file__).with_name("prompts.txt").read_text())
    assert len(prompts) == 16 and all(len(x) == 64 for x in prompts)
    opts = dict(
        tensor_parallel_size=2,
        enable_expert_parallel=mode != "tp",
        distributed_executor_backend="mp",
        max_model_len=1152,
        max_num_batched_tokens=1152,
        max_num_seqs=16,
        gpu_memory_utilization=0.4 if p == 0 and mode == "probe" else 0.74,
        enable_prefix_caching=False,
        load_format="safetensors",
        seed=2030 + p,
        disable_log_stats=False,
        trust_remote_code=False,
        enforce_eager=mode == "probe",
    )
    if mode == "probe":
        opts["moe_backend"] = "triton"
    save(
        "start",
        arm=arm,
        p=p,
        opts=opts,
        revision=Path("out/revision").read_text().strip(),
        torch=torch.__version__,
        version=vllm.__version__,
    )
    llm = LLM(model=str(Path("qwen").resolve()), **opts)
    cfg = llm.llm_engine.vllm_config
    rpc = llm.collective_rpc
    ranks = sorted(rpc(workers.info), key=lambda a: a["rank"])
    save(
        "engine",
        rank_info=ranks,
        quant=str(cfg.model_config.quantization),
        backend=str(getattr(cfg.kernel_config, "moe_backend", None)),
        dtype=str(cfg.model_config.dtype),
        graphs=str(cfg.compilation_config.cudagraph_mode),
        sizes=cfg.compilation_config.cudagraph_capture_sizes,
    )
    assert [x["rank"] for x in ranks] == [0, 1]
    assert all(x["tp"] == 2 and len(x["layers"]) == 48 for x in ranks)
    for a, b in zip(*(x["layers"] for x in ranks)):
        if mode == "tp":
            assert all(not u["ep"] and u["experts"] == 128 for u in (a, b))
            continue
        assert a["ep"] and b["ep"] and len(a["local"]) == len(b["local"]) == 64
        assert sorted(a["local"] + b["local"]) == list(range(128))
    print("Check paired partition", mode, arm, p, flush=True)
    params = {
        n: SamplingParams(temperature=0, ignore_eos=True, max_tokens=n)
        for n in [2, 4, 16, 32]
    }

    def call(b, n):
        requests = [dict(prompt_token_ids=list(x)) for x in prompts[:b]]
        t0 = time.monotonic_ns()
        rs = llm.generate(requests, params[n], use_tqdm=False)
        wall = time.monotonic_ns() - t0
        assert [list(r.prompt_token_ids) for r in rs] == prompts[:b]
        assert not any(getattr(r, "num_cached_tokens", None) for r in rs)
        y = [list(r.outputs[0].token_ids) for r in rs]
        assert len(y) == b and all(len(x) == n for x in y)

        def times(m):
            a, c = getattr(m, "first_token_ts", None), getattr(m, "last_token_ts", None)
            return [
                round(1e6 * m.first_token_latency)
                if getattr(m, "first_token_latency", None)
                else None,
                round(1e6 * (c - a)) if a and c else None,
            ]

        return dict(
            b=b,
            n=n,
            wall_ns=wall,
            metrics=[times(r.metrics) for r in rs],
            output=hashlib.sha256(json.dumps(y).encode()).hexdigest(),
        )

    batches = [1, 4, 16] if mode not in ("engine", "tp") else [1, 2, 4, 8, 16]
    for b in batches:
        save("warmup", **call(b, 4))
    if mode == "probe":
        # Time only clean requests. The callbacks below are a separate diagnostic.
        rng = random.Random(22023 + p)
        for rep in range(3):
            rng.shuffle(batches)
            for b in batches:
                save("timed", rep=rep, **call(b, 16))
        for b in [4, 1, 16]:
            rpc(workers.observe_begin)
            req = call(b, 2)
            info = rpc(workers.observe_end, args=(p, arm))
            save("routes", observations=info, **req)
            print(
                "Check observed",
                b,
                [len(z["routes"]) for z in info],
                flush=True,
            )
    if mode in ("engine", "tp"):
        rng = random.Random(21398 + p)
        for rep in range(5):
            rng.shuffle(batches)
            for b in batches:
                save("timed", rep=rep, **call(b, 32))
    if mode == "smoke" or (p == 1 and mode in ("engine", "probe", "tp")):
        for b in [1, 16]:
            rpc(workers.prof_begin)
            req = call(b, 4)
            info = rpc(workers.prof_end)
            save("profile", profiles=info, **req)
    save("done")
    print("Check complete", mode, arm, p, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4])
