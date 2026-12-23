"""Native vLLM offline batches, TTFT-only and independent arrivals. No backend override."""

from pathlib import Path
import os, time, sys, hashlib, json, random, collections


def worker_info(worker):
    import torch, vllm
    from vllm.distributed.parallel_state import get_tp_group

    root = Path(os.environ["EXPECT_ROOT"]) / "vllm"
    maps = Path("/proc/self/maps").read_text()
    assert Path(vllm.__file__).parent.resolve() == root
    loaded = [j for j in set(x.split()[-1] for x in maps.splitlines() if "_moe_C" in x)]
    if os.getenv("ROLE") == "H":
        assert loaded == [str(root / "_moe_C_stable_libtorch.abi3.so")], loaded
    return dict(
        rank=get_tp_group().rank_in_group,
        lib=bool(loaded),
        allocated=torch.cuda.memory_allocated(),
        peak=torch.cuda.max_memory_allocated(),
        free=torch.cuda.mem_get_info()[0],
    )


def start(worker):
    import torch

    torch.cuda.synchronize()
    worker.record22 = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    )
    worker.record22.start()
    return True


def stop(worker):
    import torch, tempfile

    torch.cuda.synchronize()
    p = worker.record22
    p.stop()
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        p.export_chrome_trace(f.name)
        trace = json.loads(Path(f.name).read_text())["traceEvents"]
    del worker.record22
    duration = collections.Counter()
    counts = collections.Counter()
    for x in trace:
        if x.get("cat") != "kernel" or x.get("ph") != "X":
            continue
        name = x["name"][:260]
        key = (name, str(x["args"].get("grid")), str(x["args"].get("block")))
        duration[key] += x["dur"]
        counts[key] += 1
    return [[*k, counts[k], round(v, 4)] for k, v in duration.most_common()]


def sha(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()


def main(p, arm, dst, mode):
    import inference
    from common import save
    from vllm import LLM, SamplingParams
    import vllm

    gpu = os.environ["ROLE"]
    dual = gpu == "H"
    assert dual and mode in ("graph", "eager")
    eager = mode == "eager"
    assert Path(vllm.__file__).parent == Path(os.environ["EXPECT_ROOT"]) / "vllm"
    start_time = time.perf_counter()
    llm = LLM(
        model=str(Path("qwen").resolve()),
        tensor_parallel_size=2 if dual else 1,
        enable_expert_parallel=dual,
        distributed_executor_backend="mp",
        max_model_len=2432,
        max_num_batched_tokens=4096,
        max_num_seqs=32,
        gpu_memory_utilization=0.76,
        enable_prefix_caching=False,
        load_format="safetensors",
        seed=7700 + p,
        disable_log_stats=False,
        trust_remote_code=False,
        enforce_eager=eager,
    )
    state = llm.collective_rpc(inference.worker_info)
    graph = str(llm.llm_engine.vllm_config.compilation_config.cudagraph_mode)
    print("initialized", p, arm, mode, state, graph)
    save(
        dst,
        kind="init",
        p=p,
        arm=arm,
        mode=mode,
        workers=state,
        graph=graph,
        seconds=time.perf_counter() - start_time,
    )
    tok = llm.get_tokenizer()
    subjects = [
        "filtering noise in a sensor",
        "moving data efficiently",
        "train schedules",
        "queueing delay",
        "geometric probability",
        "achieving a stable sort",
        "early printing presses",
        "matching in a bipartite graph",
        "compressing long strings",
        "precision and recall",
        "mountain rivers",
        "rotation matrices",
    ]
    inputs = []
    for j in range(32):
        text = " ".join(
            f"Exercise {i + j + p}. Give an example of {subjects[(j + i + p) % len(subjects)]}. Work through the steps in detail, then consider a related example and state one limitation."
            for i in range(115)
        )
        row = tok.encode(text, add_special_tokens=False)
        assert len(row) > 2048
        inputs.append(row[:2048])
    params = {
        n: SamplingParams(temperature=0, max_tokens=n, ignore_eos=True)
        for n in [1, 4, 8, 32, 96, 256]
    }

    def result(out, t0, n, b, s, arrival=False):
        us = (time.perf_counter_ns() - t0) / 1000
        tokens = [list(x.outputs[0].token_ids) for x in out]
        assert len(tokens) == b and all(len(x) == n for x in tokens)
        assert all(not getattr(x, "num_cached_tokens", 0) for x in out)
        return dict(
            b=b,
            n=n,
            s=s,
            us=us,
            token_hash=sha(tokens),
            prompt=sha([x[:s] for x in inputs[:b]]),
            ttft=[1e6 * x.metrics.first_token_latency for x in out],
            tpot=[
                1e6 * (x.metrics.last_token_ts - x.metrics.first_token_ts) / (n - 1)
                for x in out
            ]
            if n > 1
            else [],
        )

    def run(b, s, n):
        ins = [dict(prompt_token_ids=x[:s]) for x in inputs[:b]]
        tick = time.perf_counter_ns()
        out = llm.generate(ins, params[n], use_tqdm=False)
        return result(out, tick, n, b, s)

    def online(rep):
        engine = llm.llm_engine
        out = {}
        step = 0
        tick = time.perf_counter_ns()
        while len(out) < 8 and step < 96:
            if step < 16 and step % 2 == 0:
                engine.add_request(
                    f"arrive-{rep}-{step // 2}",
                    dict(prompt_token_ids=inputs[step // 2][:64]),
                    params[32],
                )
            for r in engine.step():
                if r.finished:
                    out[r.request_id] = r
            step += 1
        return result([out[i] for i in sorted(out)], tick, 32, 8, 64, True)

    cases = [
        (1, 64, 96),
        (2, 512, 32),
        (4, 64, 32),
        (8, 64, 96),
        (16, 64, 32),
        (32, 64, 32),
        (1, 2048, 32),
        (1, 64, 256),
    ]
    if eager:
        cases = [(1, 64, 32), (8, 64, 32), (1, 2048, 32)]
    variants = [arm]

    def select(label):
        assert label == arm

    for b, s in sorted({(b, s) for b, s, n in cases} | {(1, 512)}):
        save(dst, kind="warm", **run(b, s, 4))
    for label in variants:
        save(dst, kind="setup", label=label, swaps=select(label), **run(1, 64, 4))
    rng = random.Random(712 + p)
    if p in (1, 2):
        for label in variants:
            select(label)
            for b, s in [(1, 64), (16, 64), (1, 2048)]:
                llm.collective_rpc(inference.start)
                z = run(b, s, 4)
                trace = llm.collective_rpc(inference.stop)
                save(dst, kind="profile", label=label, trace=trace, **z)
                print("traced", b, s, label, flush=True)
    for rep in range(3):
        rng.shuffle(cases)
        for b, s, n in cases:
            rng.shuffle(variants)
            for label in variants:
                select(label)
                save(dst, kind="request", rep=rep, label=label, **run(b, s, n))
        for s in [64, 512, 2048]:
            for aa in range(2):
                save(dst, kind="prefill", aa=aa, rep=rep, label=arm, **run(1, s, 1))
        if not eager:
            try:
                save(dst, kind="arrival", rep=rep, label=arm, **online(rep))
            except Exception as e:
                save(dst, kind="failed_arrival", error=repr(e)[:170])
                raise
        print("rep", p, arm, rep, flush=True)
    save(dst, kind="end", workers=llm.collective_rpc(inference.worker_info))


if __name__ == "__main__":
    main(int(sys.argv[1]), *sys.argv[2:5])
