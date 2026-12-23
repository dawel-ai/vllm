"""Paired timing on the current stream. Times are microseconds per operation."""

import hashlib, json, time
import torch
from pathlib import Path


def bits(x):
    return x.contiguous().view(torch.uint8)


def digest(x):
    return hashlib.sha256(bits(x).cpu().numpy().tobytes()).hexdigest()


def capture(fn, n, keep=False):
    for i in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(keep_graph=keep)
    g.capture_begin()
    for i in range(n):
        fn()
    g.capture_end()
    return g


def timing(fns, n, rounds, rng, eager=False):
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    times = {k: [] for k in fns}
    order = list(fns)
    for i in range(rounds + 4):
        if i % 2:
            order.reverse()
        else:
            rng.shuffle(order)
        for k in order:
            f = fns[k]
            if eager:
                torch.cuda.synchronize()
                s = time.perf_counter_ns()
                for _ in range(n):
                    f()
                torch.cuda.synchronize()
                us = (time.perf_counter_ns() - s) / 1000 / n
            else:
                a.record()
                f()
                b.record()
                b.synchronize()
                us = a.elapsed_time(b) * 1000 / n
            if i >= 4:
                times[k].append(round(us, 6))
    return times


def save(path, **kwargs):
    with Path(path).open("a") as f:
        print(
            json.dumps(kwargs, separators=(",", ":"), allow_nan=False),
            file=f,
            flush=True,
        )


def profile(fn):
    from torch.profiler import profile as collect, ProfilerActivity
    import tempfile

    torch.cuda.synchronize()
    with collect(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        p.export_chrome_trace(f.name)
        trace = json.loads(Path(f.name).read_text())
    return [
        [
            e["name"][:256],
            e["args"].get("grid"),
            e["args"].get("block"),
            round(e["dur"], 4),
        ]
        for e in trace["traceEvents"]
        if e.get("cat") == "kernel" and e.get("ph") == "X"
    ]
