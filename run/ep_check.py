# SPDX-License-Identifier: Apache-2.0
"""Two physical ranks, the actual installed build, ordered local oracle and NCCL."""

import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from vllm import _custom_ops as ops


def bits(x):
    return hashlib.sha256(
        x.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def main(dst, arm, p):
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    assert dist.get_world_size() == 2 and rank == dist.get_rank()
    torch.manual_seed(25000 + p)
    op = torch.ops._moe_C.moe_sum
    stream = torch.cuda.Stream()
    with (
        (dst / f"check-{arm}-{p}-{rank}.jsonl").open("x") as log,
        torch.cuda.stream(stream),
        torch.inference_mode(),
    ):

        def check_one(t, h, k, dt, kind):
            dtype = getattr(torch, dt)
            x = torch.randn((t, k, h), device="cuda", dtype=dtype)
            ids = torch.randint(
                0,
                128,
                (t, k),
                device="cuda",
                dtype=torch.int32 if p % 2 else torch.int64,
            )
            if kind == "rank0":
                ids.remainder_(64)
            if kind == "rank1":
                ids.remainder_(64).add_(64)
            if kind == "empty":
                ids.fill_(-1)
            if kind == "invalid":
                ids[::2, 1::2] = -1
            dist.broadcast(x, 0)
            dist.broadcast(ids, 0)
            table = torch.arange(128, device="cuda", dtype=torch.int32)
            mapping = torch.where(table // 64 == rank, table % 64, -1)
            live = (ids >= 0) & (mapping[ids.clamp_min(0).long()] >= 0)
            own = x.masked_fill(~live[:, :, None], float("nan"))
            partial = torch.empty((t, h), device="cuda", dtype=dtype)

            def local():
                op(own, partial, ids, mapping)

            def ref():
                acc = torch.zeros_like(partial, dtype=torch.float32)
                for i in range(k):
                    acc.add_(own[:, i].float().masked_fill(~live[:, i, None], 0))
                return acc.to(dtype)

            local()
            original = ref()
            assert torch.equal(partial.view(torch.int16), original.view(torch.int16))
            combined = original.clone()
            dist.all_reduce(combined)
            dist.all_reduce(partial)
            assert torch.equal(combined.view(torch.int16), partial.view(torch.int16))
            # Capture the actual extension and NCCL collective on each rank.
            dist.barrier()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            g.capture_begin()
            local()
            dist.all_reduce(partial)
            g.capture_end()
            g.replay()
            assert torch.equal(combined.view(torch.int16), partial.view(torch.int16))
            own.mul_(0.5)
            other = ref()
            dist.all_reduce(other)
            g.replay()
            assert torch.equal(other.view(torch.int16), partial.view(torch.int16))
            print(
                json.dumps(
                    dict(
                        p=p,
                        rank=rank,
                        t=t,
                        h=h,
                        k=k,
                        dt=dt,
                        kind=kind,
                        ids=bits(ids),
                        x=bits(x),
                        live=int(live.sum()),
                        valid=int((ids >= 0).sum()),
                        local=bits(original),
                        combined=bits(combined),
                        changed=bits(other),
                    )
                ),
                file=log,
            )

        for t, h, k in [
            (1, 2048, 8),
            (1, 2304, 16),
            (1, 4096, 16),
            (7, 2056, 9),
            (8, 8192, 8),
            (9, 8192, 8),
            (4, 5120, 10),
            (3, 3072, 4),
            (17, 7168, 6),
        ]:
            for dtype in ("float16", "bfloat16"):
                for kind in ("mixed", "invalid", "empty", "rank0", "rank1"):
                    check_one(t, h, k, dtype, kind)
    dist.barrier()
    dist.destroy_process_group()
    print("rank", rank, p, "ok", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
