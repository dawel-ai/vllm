"""Three-process randomized comparison of two identical stock wheels and one patch."""

import gc
import json
import sys
import time
import random
import os
import subprocess
import hashlib
import itertools
from pathlib import Path
from contextlib import ExitStack


# Extra negative controls use the unchanged path. All T are real, distinct shapes.
def cases():
    return list(
        dict.fromkeys(
            [
                (t, d, k, "normal")
                for d in ["fp16", "bf16"]
                for k in (4, 8)
                for t in (1, 8, 512, 1023, 1024, 1025)
            ]
            + [(t, "bf16", 8, "normal") for t in (2, 4, 16, 32, 128, 2048, 4096)]
            + [
                (t, "bf16", 8, m)
                for t in (8, 512)
                for m in ["pad", "bias", "i64", "gap"]
            ]
            + [(8, "bf16", 2, "normal")]
        )
    )


def worker(fd):
    from native import make, torch, digest, profile, capture

    root = Path(os.environ["EXPECT_ROOT"]) / "vllm"
    direct = os.environ.get("DIRECT_EXTENSION") == "1"
    if direct:
        torch.ops.load_library(str(root / "_moe_C_stable_libtorch.abi3.so"))
    else:
        from vllm import _custom_ops as ops
        import vllm
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
            fused_topk,
        )

        assert Path(vllm.__file__).parent == root
    op = torch.ops._moe_C.topk_softmax
    answer = lambda x: print(json.dumps(x, separators=(",", ":")), file=fd, flush=True)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        op(*make(1, torch.bfloat16, 8))
        torch.cuda.synchronize()
        lib = root / "_moe_C_stable_libtorch.abi3.so"
        mapped = {
            x.split()[-1]
            for x in Path("/proc/self/maps").read_text().splitlines()
            if "_moe_C" in x
        }
        assert mapped == {str(lib)}
        answer(hashlib.sha256(lib.read_bytes()).hexdigest())
        gc.disable()
        allowed = os.sched_getaffinity(0)
        for line in sys.stdin:
            kind, *values = json.loads(line)
            if kind == "load":
                t, d, k, m, cpu, trace = values
                os.sched_setaffinity(0, allowed if cpu < 0 else {cpu})
                dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[d]
                a = make(t, dt, k, 128, m)
                hidden = torch.empty((t, 128), device="cuda", dtype=dt)

                def raw():
                    op(*a)

                def wrapper():
                    ops.topk_softmax(*a)

                def full():
                    return fused_topk(hidden, a[3], k, True, indices_type=torch.int32)

                def alloc():
                    return (
                        torch.empty_like(a[0]),
                        torch.empty_like(a[1]),
                        torch.empty_like(a[2]),
                    )

                raw()
                ref = [digest(x) for x in a[:4]]
                fns = {"op": raw}
                if not direct:
                    fns["wrapper"] = wrapper
                if m == "normal" and not direct:
                    assert list(map(digest, full())) == ref[:3]
                    fns.update(full=full, alloc=alloc)
                n = 64 if t <= 128 else 24
                g = capture(raw, n)
                g.replay()
                assert [digest(x) for x in a[:4]] == ref
                for fn in fns.values():
                    for _ in range(16):
                        fn()
                ev0, ev1 = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                ev0.record()
                g.replay()
                ev1.record()
                ev1.synchronize()
                kernels = profile(lambda: [raw() for _ in range(24)]) if trace else []
                answer([ref, list(fns), kernels])
            else:
                torch.cuda.synchronize()
                if kind == "graph":
                    ev0.record()
                    for i in range(3):
                        g.replay()
                    ev1.record()
                    ev1.synchronize()
                    answer([ev0.elapsed_time(ev1) * 1000 / (3 * n)])
                elif kind == "event":
                    ev0.record()
                    raw()
                    ev1.record()
                    ev1.synchronize()
                    answer([ev0.elapsed_time(ev1) * 1000])
                else:
                    fn = fns[kind]
                    start = time.perf_counter_ns()
                    for i in range(96):
                        fn()
                    host = time.perf_counter_ns()
                    torch.cuda.synchronize()
                    answer(
                        [
                            (host - start) / 96000,
                            (time.perf_counter_ns() - start) / 96000,
                        ]
                    )


def trial(dst, p, mode):
    cpus = sorted(os.sched_getaffinity(0))
    cpu = cpus[(2 * p + 1) % len(cpus)]
    rng = random.Random(890147 + 559 * p)
    order = list(itertools.permutations("ABC"))[(p * 5) % 6]
    binaries = {"A": "stock", "B": "patched", "C": "stock"}
    if mode == "compare":
        binaries["C"] = "prior"
    with ExitStack() as stack:
        children = {}
        for key in order:
            root = str(Path("bin", binaries[key], "install").resolve())
            env = dict(
                os.environ,
                EXPECT_ROOT=root,
                PYTHONPATH=root + ":" + os.environ.get("PYTHONPATH", ""),
            )
            r, w = os.pipe()
            proc = stack.enter_context(
                subprocess.Popen(
                    [sys.executable, "-Bu", __file__, "child", str(w)],
                    env=env,
                    stdin=subprocess.PIPE,
                    text=True,
                    pass_fds=(w,),
                )
            )
            os.close(w)
            stack.callback(proc.stdin.close)
            children[key] = (proc, stack.enter_context(os.fdopen(r)))

        def recv(key):
            s = children[key][1].readline()
            assert s, key
            return json.loads(s)

        hashes = {k: recv(k) for k in order}
        if mode == "compare":
            assert len(set(hashes.values())) == 3
        else:
            assert hashes["A"] == hashes["C"] != hashes["B"]

        def ask(key, args):
            print(json.dumps(args), file=children[key][0].stdin, flush=True)
            return recv(key)

        todo = []
        for t, d, k, m in cases():
            flag = (t, d, k, m) in [
                (1024, "fp16", 4, "normal"),
                (1, "bf16", 8, "normal"),
                (1025, "bf16", 8, "normal"),
                (512, "bf16", 8, "normal"),
                (1024, "bf16", 4, "normal"),
                (8, "bf16", 8, "normal"),
            ]
            if mode == "focus" and not flag:
                continue
            if mode == "rotation":
                # Retest the R22 outlier, every >2% primary B200 field
                # in op/wrapper/full, and controls. Six fresh process sets
                # cover each launch order once, each wheel in each position.
                if (t, d, k, m) not in {
                    (1024, "fp16", 4, "normal"),
                    (1, "bf16", 8, "normal"),
                    (1, "fp16", 4, "normal"),
                    (2, "bf16", 8, "normal"),
                    (8, "bf16", 8, "gap"),
                    (8, "bf16", 8, "pad"),
                    (8, "fp16", 8, "normal"),
                    (128, "bf16", 8, "normal"),
                    (512, "bf16", 4, "normal"),
                    (512, "bf16", 8, "gap"),
                    (512, "bf16", 8, "normal"),
                    (1025, "fp16", 4, "normal"),
                    (1025, "fp16", 8, "normal"),
                }:
                    continue
                flag = False
            if mode == "compare" and not (t <= 1024 and m == "normal" and k in (4, 8)):
                continue
            for pinned in [True, False] if flag and mode != "compare" else [True]:
                todo.append((t, d, k, m, flag, pinned))
        rng.shuffle(todo)
        for t, d, k, m, flag, pinned in todo:
            state = {
                j: ask(j, ["load", t, d, k, m, cpu if pinned else -1, flag and pinned])
                for j in order
            }
            if mode == "compare" and state["C"][:2] != state["A"][:2]:
                with open(dst, "a") as f:
                    print(
                        json.dumps(
                            dict(
                                p=p,
                                t=t,
                                d=d,
                                k=k,
                                mode=m,
                                hashes=hashes,
                                mismatch={j: q[0] for j, q in state.items()},
                            )
                        ),
                        file=f,
                    )
                continue
            assert all(z[:2] == state["A"][:2] for z in state.values())
            methods = state["A"][1] + ["event", "graph"]
            vals = {i: {j: [] for j in order} for i in methods}
            sequences = {i: [] for i in methods}
            permutations = list(itertools.permutations("ABC"))
            for it in range((36 if flag else 18) + 6):
                rng.shuffle(methods)
                if it % 6 == 0:
                    rng.shuffle(permutations)
                for fn in methods:
                    seq = permutations[it % 6]
                    for j in seq:
                        row = ask(j, [fn])
                        if it >= 6:
                            vals[fn][j].append(row)
                    if it >= 6:
                        sequences[fn].append("".join(seq))
            with open(dst, "a") as f:
                print(
                    json.dumps(
                        dict(
                            t=t,
                            d=d,
                            k=k,
                            mode=m,
                            p=p,
                            cpu=cpu if pinned else -1,
                            focus=flag,
                            order=order,
                            hashes=hashes,
                            out=state["A"][0],
                            traces={j: state[j][2] for j in order},
                            sequences=sequences,
                            data=vals,
                        ),
                        separators=(",", ":"),
                    ),
                    file=f,
                )
            print("paired", p, t, d, k, m, pinned, flush=True)
        for proc, _ in children.values():
            proc.stdin.close()
        for proc, _ in children.values():
            assert proc.wait() == 0


if __name__ == "__main__":
    if sys.argv[1] == "child":
        worker(os.fdopen(int(sys.argv[2]), "w"))
    else:
        trial(sys.argv[1], int(sys.argv[2]), sys.argv[3])
