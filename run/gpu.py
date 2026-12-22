# SPDX-License-Identifier: Apache-2.0
"""Standalone reproduction of the paired CUDA paths. Run from the evidence root."""

import gzip
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch


def build(mode, checkout):
    src = (checkout / "csrc/moe/moe_align_sum_kernels.cu").read_text()
    expected = {
        "stock": "25bc4b95922a1f710eda3ff8ee657d0b555dae3f386053c5c47e838d1fa71280",
        "release": "732d5b10c46a5693fb7901b57c121d73c6da85ad5bb8ece57acd6b3720f4fe98",
    }
    assert hashlib.sha256(src.encode()).hexdigest() == expected[mode]
    reg = """
#include <torch/csrc/stable/library.h>
STABLE_TORCH_LIBRARY_FRAGMENT(sum20_MODE, m) {
  m.def("moe_sum(Tensor input, Tensor! output, Tensor? topk_ids=None, Tensor? expert_map=None) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(sum20_MODE, CUDA, m) {
  m.impl("moe_sum", TORCH_BOX(&moe_sum));
}
""".replace("MODE", mode)
    Path("build").mkdir(exist_ok=True)
    file = Path("build", mode + ".cu")
    file.write_text(src + reg)
    lib = Path(torch.__file__).parent
    sm = "".join(map(str, torch.cuda.get_device_capability()))
    cmd = [
        "nvcc",
        "-std=c++20",
        "-O3",
        "--expt-relaxed-constexpr",
        "--extended-lambda",
        "-DNDEBUG",
        "-DUSE_CUDA",
        "-DTORCH_TARGET_VERSION=0x020B000000000000ULL",
        "-arch=sm_" + sm,
        "--shared",
        "-Xcompiler=-fPIC",
        "-I" + str(checkout / "csrc"),
        "-I" + str(lib / "include"),
        str(file),
        "-L" + str(lib / "lib"),
        "-ltorch",
        "-ltorch_cpu",
        "-lc10",
        "-ltorch_cuda",
        "-lc10_cuda",
        "-o",
        "build/" + mode + ".so",
    ]
    start = time.monotonic()
    subprocess.run(cmd, check=True)
    print(
        mode,
        hashlib.sha256(src.encode()).hexdigest(),
        round(time.monotonic() - start, 2),
        flush=True,
    )


def raw(x):
    return x.contiguous().view(torch.uint8)


def bits(x):
    return hashlib.sha256(raw(x).cpu().numpy().tobytes()).hexdigest()


def tensors(shape, qa):
    t, h, k, d, r = shape
    dtype = {"bf": torch.bfloat16, "fp": torch.float16, "float": torch.float32}[d]

    def make(*size):
        return torch.randn(*size, device="cuda", dtype=dtype)

    x = make(t, k, h)
    if r == "strided":
        x = make(t, k, h * 2)[:, :, ::2]
    if r == "offset":
        x = make(t * k * h + 1)[1:].view(t, k, h)
    if r == "padded":
        x = make(t, k + 1, h)[:, :k]
    tk = emap = None
    if r in ("ep", "ids", "none", "all", "i64", "idstride"):
        tk = torch.randint(
            0,
            128,
            (t, k),
            device="cuda",
            dtype=torch.int64 if r == "i64" else torch.int32,
        )
        if r == "idstride":
            tk = torch.stack((tk, tk), -1)[..., 0]
        emap = torch.arange(128, device="cuda", dtype=torch.int32)
        emap[::2] = -1
        if r == "none":
            emap.fill_(-1)
        if r == "all":
            emap.abs_()
        if r == "ids":
            emap = None
        if qa and r != "all":
            tk[::2, ::2] = -1
        if qa:
            masked = tk < 0
            if emap is not None:
                masked |= emap[tk.clamp_min(0).long()] < 0
            x[masked] = float("nan")
    offset = 9 if r == "offset" else 8
    mem = torch.full((t * h + offset + 8,), 42, device="cuda", dtype=dtype)
    y = mem[offset : offset + t * h].view(t, h)
    return x, y, tk, emap, (mem[:offset], mem[-8:])


def capture(fn, n):
    g = torch.cuda.CUDAGraph()
    g.capture_begin()
    try:
        for _ in range(n):
            fn()
    finally:
        g.capture_end()
    return g


def timing(arms, repeat, rounds, rng, graph):
    order = list(arms)
    res = {s: [] for s in order}
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for i in range(rounds + 4):
        if i % 2:
            order.reverse()
        else:
            rng.shuffle(order)
        for s in order:
            fn = arms[s]
            if graph:
                begin.record()
                fn()
                end.record()
                end.synchronize()
                us = begin.elapsed_time(end) * 1000 / repeat
            else:
                torch.cuda.synchronize()
                tick = time.perf_counter_ns()
                for _ in range(repeat):
                    fn()
                torch.cuda.synchronize()
                us = (time.perf_counter_ns() - tick) / 1000 / repeat
            if i >= 4:
                res[s].append(round(us, 5))
    return res


def library(path):
    torch.ops.load_library(str(Path(path).resolve()))


def kernels(arms):
    import importlib.metadata as md

    module = md.distribution("vllm").locate_file("vllm")
    (base,) = module.glob("_moe_C*.so")
    library(base)
    actions = {"wheel": torch.ops._moe_C.moe_sum}
    for name in arms:
        library(Path("build", name + ".so"))
        actions[name] = getattr(torch.ops, "sum20_" + name).moe_sum
    return actions


def make(row):
    t, h, k, d, r, live = row
    x, y, ids, em, guards = tensors(row[:5], False)
    if live >= 0:
        assert ids is not None and 0 <= live <= k
        perm = torch.rand((t, k), device="cuda").argsort(dim=1)
        local = perm < live
        val = perm * 2 + 1
        ids.copy_(torch.where(local, val, perm * 2 if em is not None else -1))
        x[~local] = float("nan")
    else:
        local = (
            torch.ones((t, k), device=x.device, dtype=torch.bool)
            if ids is None
            else em[ids.long()] >= 0
        )
        if ids is not None:
            x[~local] = float("nan")
    return (x, y, ids, em), guards, local


def check(fn, args):
    x, y, ids, em = args
    fn(*args)
    return y.clone()


def replay(rows, ops, p, phase, lane, dst):
    rng = random.Random(411790 + (phase != "tune") * 10000 + p)
    torch.manual_seed(911900 + 10000 * (phase != "tune") + p)
    if phase == "final":
        rng.seed(21870226 + p)
        torch.manual_seed(22116470 + p)
    if phase == "recheck":
        rng.seed(1281092 + p)
        torch.manual_seed(1419725 + p)
    if phase == "audit":
        rng.seed(31021709 + p)
        torch.manual_seed(83415912 + p)
    if phase == "envelope":
        rng.seed(84761219 + p)
        torch.manual_seed(42139827 + p)
    rng.shuffle(rows)
    with (
        torch.inference_mode(),
        torch.cuda.stream(torch.cuda.Stream()),
        (dst / (phase + str(p) + ".jsonl")).open("x") as f,
    ):
        for row in rows:
            t, h, k, dt, r, live = row
            args, guards, local = make(row)
            x, y, ids, em = args
            ref = check(ops["wheel"], args)
            if phase not in ("large", "recheck", "audit", "envelope"):
                gold = torch.zeros_like(y, dtype=torch.float32)
                for j in range(k):
                    gold.add_(x[:, j].float().masked_fill(~local[:, j, None], 0.0))
                assert torch.equal(raw(ref), raw(gold.to(y.dtype))), row
            repeat = 32 if t < 64 else 8 if t <= 256 else 2
            if phase in ("audit", "envelope"):
                repeat = max(4, min(128, (512 * 1024**2) // x.nbytes))
            graph = {}
            calls = {}
            for name, op in ops.items():

                def run(op=op):
                    op(*args)

                calls[name] = run
                y.fill_(float("inf"))
                run()
                assert torch.equal(raw(ref), raw(y)), (row, name, "eager")
                g = capture(run, repeat)
                y.fill_(float("inf"))
                g.replay()
                assert torch.equal(raw(ref), raw(y)), (row, name, "graph")
                graph[name] = g
            rounds = (
                32
                if phase == "tune" or (t == 1 and k == 16 and h in [2304, 4096])
                else 16
            )
            if phase in ("recheck", "audit", "envelope"):
                rounds = 64
            record = dict(
                shape=row,
                graph=timing(
                    {name: g.replay for name, g in graph.items()},
                    repeat,
                    rounds,
                    rng,
                    True,
                ),
            )
            if (
                phase not in ("large", "tune")
                and t in (1, 8)
                and h in (2048, 2304, 4096, 7168, 8192)
                and live in (-1, 0, k // 2, k)
            ):
                if phase == "envelope":
                    record["eager"] = timing(calls, 128, 80, rng, False)
                else:
                    record["eager"] = timing(calls, 32, 12, rng, False)
            if live >= 0:
                x.neg_()
                ref2 = check(ops["wheel"], args)
                for g in graph.values():
                    y.fill_(float("inf"))
                    g.replay()
                    assert torch.equal(raw(ref2), raw(y))
            assert all((m == 42).all() for m in guards)
            print(json.dumps(record, separators=(",", ":")), file=f)
    print(phase, p, len(rows), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build("stock", Path(sys.argv[2]))
        build("release", Path(sys.argv[3]))
    else:
        phase, p = sys.argv[1], int(sys.argv[2])
        assert phase in ("final", "large", "audit", "envelope")
        with gzip.open(Path("raw/B200") / (phase + "-1.jsonl.gz"), "rt") as f:
            shapes = sorted(tuple(json.loads(s)["shape"]) for s in f)
        ops = kernels(["stock", "release"])
        if phase in ("audit", "envelope"):
            ops["sham"] = ops["stock"]
        target = Path("new")
        target.mkdir(exist_ok=True)
        replay(shapes, ops, p, phase, "release", target)
