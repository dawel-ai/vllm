# SPDX-License-Identifier: Apache-2.0
"""Read-only diagnostics on real vLLM worker processes, outside request timing."""

import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch


def info(worker):
    import vllm
    from vllm.distributed.parallel_state import get_ep_group, get_tp_group
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    (lib,) = Path(vllm.__file__).parent.glob("_moe_C*.so")
    assert str(lib.resolve()) in Path("/proc/self/maps").read_text()
    assert lib.resolve().is_relative_to(Path(os.environ["EXPECT_ROOT"]))
    ep, tp = get_ep_group(), get_tp_group()
    state = []
    for n, mod in worker.get_model().named_modules():
        if isinstance(mod, RoutedExperts):
            mapping = mod.expert_map
            local = (
                [] if mapping is None else (mapping >= 0).nonzero().flatten().tolist()
            )
            state.append(
                dict(
                    name=n.split("layers.")[-1][-70:],
                    ep=mod.use_ep,
                    local=local,
                    experts=int(mod.local_num_experts),
                )
            )
    return dict(
        rank=tp.rank_in_group,
        ep=ep.world_size,
        tp=tp.world_size,
        so=hashlib.sha256(lib.read_bytes()).hexdigest(),
        version=vllm.__version__,
        layers=state,
    )


def prof_begin(worker):
    torch.cuda.synchronize()
    worker.prof20 = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    )
    worker.prof20.start()
    return True


def prof_end(worker):

    from vllm.distributed.parallel_state import get_tp_group

    rank = get_tp_group().rank_in_group
    torch.cuda.synchronize()
    prof = worker.prof20
    prof.stop()
    name = Path("/tmp") / f"r20-{os.getpid()}-{rank}.json"
    prof.export_chrome_trace(str(name))
    data = json.loads(name.read_text())["traceEvents"]
    name.unlink()
    del worker.prof20
    records = defaultdict(list)
    for ev in data:
        if ev.get("cat") != "kernel" or ev.get("ph") != "X":
            continue
        symbol = ev["name"]
        s = symbol.lower()
        cat = (
            "sum"
            if "moe_sum" in s
            else "expert"
            if "fused_moe_kernel" in s
            else "quant"
            if "quant" in s
            else "comm"
            if any(
                t in s
                for t in [
                    "allreduce",
                    "all_reduce",
                    "allgather",
                    "nccl",
                    "reducescatter",
                    "reduce_scatter",
                    "all_gather",
                ]
            )
            else "other"
        )
        a = ev.get("args", {})
        key = (
            cat,
            symbol[:360],
            tuple(a.get("grid", [])),
            tuple(a.get("block", [])),
        )
        records[key].append(round(ev["dur"] * 1000))
    return dict(
        rank=rank,
        records=[
            dict(kind=k[0], symbol=k[1], grid=k[2], block=k[3], ns=v)
            for k, v in records.items()
        ],
    )


def observe_begin(worker):
    """Collect actual rank-local expert choices in a separate eager execution."""
    from vllm import _custom_ops as ops

    old = ops.moe_sum
    routes = []
    samples = []

    def obs(input, output, topk_ids=None, expert_map=None):
        ans = old(input, output, topk_ids, expert_map)
        if topk_ids is not None and expert_map is not None:
            if len(routes) == 72:
                samples.append(input.clone())
            routes.append((topk_ids.clone(), expert_map.clone(), output.clone()))
        return ans

    worker.instruments20 = (old, routes, samples)
    ops.moe_sum = obs
    return True


@torch.inference_mode()
def observe_end(worker, block, arm):
    from vllm import _custom_ops as ops

    old, routes, samples = worker.instruments20
    ops.moe_sum = old
    del worker.instruments20
    from vllm.distributed.parallel_state import get_tp_group

    rank = get_tp_group().rank_in_group
    records = []
    for i, (ids, em, out) in enumerate(routes):
        valid = (ids >= 0) & (em[ids.long().clamp_min(0)] >= 0)
        local = ids[valid].cpu()
        tokens = torch.bincount(local.long(), minlength=128)
        records.append(
            dict(
                layer=i % 48,
                t=int(ids.shape[0]),
                k=int(ids.shape[1]),
                live=int(tokens.sum()),
                active=int((tokens > 0).sum()),
                hist=tokens.tolist(),
                route=hashlib.sha256(
                    ids.contiguous().cpu().numpy().tobytes()
                ).hexdigest(),
                y=hashlib.sha256(
                    out.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                ).hexdigest(),
            )
        )
    rec = dict(rank=rank, routes=records)
    if samples and len(routes) >= 73:
        import random

        from gpu import bits, capture, raw, timing

        ids, em, expected = routes[72]
        x = samples[0]
        mask = (ids >= 0) & (em[ids.long().clamp_min(0)] >= 0)
        y = torch.empty_like(expected)
        rec["valid_input"] = bits(x.reshape(mask.numel(), -1)[mask.reshape(-1)])
        torch.cuda.synchronize()
        with torch.cuda.stream(torch.cuda.Stream()):

            def local():
                old(x, y, ids, em)

            local()
            assert torch.equal(raw(y), raw(expected))
            graph = capture(local, 64)
            y.fill_(float("nan"))
            graph.replay()
            assert torch.equal(raw(y), raw(expected))
            rec["sum_us"] = timing(
                {"local": graph.replay}, 64, 40, random.Random(block), True
            )["local"]
        torch.cuda.synchronize()
    return rec
