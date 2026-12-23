"""Run in a fresh interpreter with one installed vLLM wheel on sys.path."""

import os, sys, random, time, hashlib
from pathlib import Path
from itertools import product
from common import torch, save, capture, timing, digest, profile


def make(t, dt, k, e=128, mode="normal"):
    torch.manual_seed(4928 + t + 777 * k + e)
    x = torch.randn(t, e + (16 if mode == "gap" else 0), device="cuda", dtype=dt)[:, :e]
    if mode == "column":
        x = x.T.contiguous().T
    if mode == "ties":
        x[::2] = 0
        x[1::2, ::2] = 12
    if mode == "inf":
        x[::4] = float("nan")
        x[1::4, 4] = float("inf")
        x[2::4, 0] = -float("inf")
        x[3::4] = -float("inf")
    if mode == "sharp":
        x.mul_(140)
    w = torch.empty(t, k, device="cuda", dtype=torch.float)
    j = torch.empty_like(w, dtype=torch.int64 if mode == "i64" else torch.int32)
    h = torch.empty_like(w, dtype=torch.int32)
    pad = torch.arange(t, device="cuda") % 4 == 0 if mode == "pad" else None
    bias = torch.randn(e, device="cuda") if mode == "bias" else None
    return (w, j, h, x, mode != "raw", bias, pad)


def check(op, dst, san):
    types = [torch.bfloat16, torch.float16]
    grid = list(
        product(
            [1, 3, 4, 5, 31, 1023, 1024, 1025, 2048],
            types,
            [4, 8],
            [128],
            ["ties", "pad", "inf", "bias", "i64", "gap", "raw", "sharp"],
        )
    )
    grid += list(
        product(
            [3, 257],
            types + [torch.float32],
            [2, 4, 8, 10, 16],
            [64, 112, 128, 160, 256],
            ["normal"],
        )
    )
    grid += list(product([3], types, [8], [128], ["column"]))
    if san:
        grid = list(
            product(
                [1, 5, 63, 1023, 1024, 1025],
                types,
                [4, 8],
                [128],
                ["normal", "ties", "pad"],
            )
        )
    else:
        grid += list(product(range(1, 1026), types, [4, 8], [128], ["normal"]))
    for idx, (t, dt, k, e, mode) in enumerate(grid):
        args = make(t, dt, k, e, mode)

        def fn():
            op(*args)

        row = dict(t=t, d=str(dt), k=k, e=e, mode=mode)
        if mode == "column":
            try:
                fn()
            except RuntimeError:
                save(dst, **row, rejected=True)
                continue
            raise AssertionError("unexpected nonunit inner stride")

        def read(call):
            for x in args[:3]:
                x.fill_(-77)
            call()
            return list(map(digest, args[:3]))

        a = read(fn)
        graph = capture(fn, 1)
        b = read(graph.replay)
        args[3].neg_()
        c = read(graph.replay)
        d = read(fn)
        assert a == b and c == d, (idx, row)
        save(dst, **row, eager=a, graph=b, updated=c)
        if idx % 500 == 0:
            print(idx, len(grid))


def bench(op, ops, dst, p):
    if ops is not None:
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            fused_topk,
        )
    import gc

    rng = random.Random(6781 + p)
    cases = [
        (t, torch.bfloat16, 8, 128, "normal")
        for t in [
            1,
            2,
            4,
            8,
            16,
            32,
            64,
            128,
            256,
            512,
            768,
            1023,
            1024,
            1025,
            2048,
            4096,
        ]
    ]
    cases += list(
        product(
            [1, 16, 512, 1024],
            [torch.float16, torch.bfloat16],
            [4, 8],
            [128],
            ["normal"],
        )
    )
    cases += list(
        product([8, 512], [torch.bfloat16], [8], [128], ["gap", "pad", "bias", "i64"])
    )
    cases += [
        (8, torch.bfloat16, k, e, "normal")
        for k, e in [(2, 128), (8, 64), (8, 256), (10, 128)]
    ]
    cases = list(dict.fromkeys(cases))
    rng.shuffle(cases)
    gc.disable()
    for t, dt, k, e, mode in cases:
        args = make(t, dt, k, e, mode)
        hidden = torch.empty((t, 128), device="cuda", dtype=dt)

        def call():
            op(*args)

        def wrapper():
            ops.topk_softmax(*args)

        def full():
            return fused_topk(hidden, args[3], k, True, indices_type=torch.int32)

        call()
        ref = list(map(digest, args[:3]))
        fns = {"op": call, "aa": call}
        if ops is not None:
            fns["wrapper"] = wrapper
        if mode == "normal" and ops is not None:
            assert list(map(digest, full())) == ref
            fns["full"] = full
        n = 48 if t < 128 else (16 if t <= 1024 else 6)
        g = capture(call, n)
        dist = timing(dict(graph=g.replay, aa=g.replay), n, 30, rng)
        eager = timing(fns, n, 17, rng, True)
        host = {key: [] for key in fns}
        event = []
        a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        order = list(fns)
        for i in range(37):
            rng.shuffle(order)
            for key in order:
                f = fns[key]
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                for z in range(8):
                    f()
                elapsed = (time.perf_counter_ns() - start) / 8000
                if i >= 6:
                    host[key].append(elapsed)
            torch.cuda.synchronize()
            a.record()
            call()
            b.record()
            b.synchronize()
            if i >= 6:
                event.append(a.elapsed_time(b) * 1000)
        trace = (
            profile(lambda: [call() for _ in range(12)])
            if p <= 2 and t in (1, 8, 1024, 1025)
            else []
        )
        save(
            dst,
            p=p,
            t=t,
            d=str(dt),
            e=e,
            k=k,
            mode=mode,
            out=ref,
            graph=dist,
            eager=eager,
            host=host,
            event=event,
            trace=trace,
        )
    gc.enable()


if __name__ == "__main__":
    command = sys.argv[1]
    out = sys.argv[2]
    root = Path(os.environ["EXPECT_ROOT"]) / "vllm"
    lib = root / "_moe_C_stable_libtorch.abi3.so"
    ops = None
    if command in ("san", "replica"):
        torch.ops.load_library(str(lib))
    else:
        import vllm
        from vllm import _custom_ops as ops

        assert Path(vllm.__file__).resolve().parent == root
    op = torch.ops._moe_C.topk_softmax
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        op(*make(1, torch.bfloat16, 8))
        loaded = {
            x.split()[-1]
            for x in Path("/proc/self/maps").read_text().splitlines()
            if "_moe_C" in x
        }
        assert loaded == {str(lib)}, loaded
        print(
            command,
            lib.parent.parent.parent.name,
            hashlib.sha256(lib.read_bytes()).hexdigest(),
            torch.__version__,
        )
        if command in ("bench", "replica"):
            bench(op, ops, out, int(sys.argv[3]))
        else:
            check(op, out, command == "san")
