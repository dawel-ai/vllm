"""Host and profiler outcomes are reported separately. Compare only within model."""

import re
from collections import defaultdict, Counter
from statistics import median as med

from models22 import requests, profiles, quantile
from stats22 import summary


def family(name):
    s = name.lower()
    for k, rule in [
        ("Top-K", "topkgating"),
        ("SiLU × up + FP4", "silu_mul_cvt_fp16_to_fp4"),
        ("FP4 quantization", "cvt_fp16_to_fp4"),
        ("Collectives", "allreduce|all_reduce|nccl|reducescatter|allgather"),
        ("FP8 expert W13", r"deep_gemm::fp8_gemm_kernel(?:_swapab)?<1536u, 2048u"),
        ("FP8 expert W2", r"deep_gemm::fp8_gemm_kernel(?:_swapab)?<2048u, 768u"),
        ("Attention", "flash::|flash_attn|fmha|paged_attention|flashinfer::attention"),
        ("Other GEMM", "nvjet|blockscaled|gemm|cutlass::device_kernel|nvf4|mma_"),
        ("Other FP4 conversions", "fp4_quant|quant.*fp4"),
        ("Other conversions", "quant|blockscale|cvt_fp8"),
        ("Norm and rotary", "norm|rotary|rope"),
        ("Other routing", "moe|expert|permut|topk"),
    ]:
        if re.search(rule, s):
            return k
    return "Other"


def ranks(rows):
    buckets = defaultdict(Counter)
    counts = defaultdict(Counter)
    grid = defaultdict(Counter)
    traces = []
    for row in rows:
        if row["kind"] != "profile":
            continue
        key = row["label"], row["b"], row["s"]
        for rank, trace in enumerate(row["trace"]):
            for name, g, b, n, us in trace:
                fam = family(name)
                buckets[key][fam] += us
                counts[key][fam] += n
                if fam in ("Top-K", "SiLU × up + FP4", "FP4 quantization"):
                    grid[key][(fam, g, b, name)] += n
    for key, c in sorted(buckets.items()):
        total = sum(c.values())
        for fam, us in c.most_common():
            share = us / total
            traces.append(
                dict(
                    arm=key[0],
                    b=key[1],
                    s=key[2],
                    family=fam,
                    calls=counts[key][fam],
                    us=us,
                    share=share,
                    ideal_kernel_sum_speedup=1 / (1 - share),
                    half_time_kernel_sum_speedup=1 / (1 - share / 2),
                )
            )
    launches = [
        dict(arm=k[0], b=k[1], s=k[2], family=f, grid=g, block=b, name=name, calls=n)
        for k, c in sorted(grid.items())
        for (f, g, b, name), n in c.most_common()
    ]
    return traces, launches


def model(rows, right, eager=False):
    combos = set()
    mixed = defaultdict(dict)
    for r in rows:
        p, a = r["file"].split("-")
        r["proc"] = int(p)
        assert r.get("label", a) == a
        assert r["kind"] != "failed_arrival"
        if r["kind"] == "end":
            combos.add((int(p), a))
        if r["kind"] == "init":
            assert ("NONE" in r["graph"]) == eager
        if "token_hash" in r and r["kind"] not in ("request", "prefill", "arrival"):
            key = r["proc"], r["kind"], r["s"], r["b"], r["n"]
            mixed[key][a] = (r["prompt"], r["token_hash"])
    assert combos == {(p, k) for p in range(1, 6) for k in ("stock", right)}
    other = [
        str(k) for k, v in mixed.items() if len(v) != 2 or len(set(v.values())) != 1
    ]
    out = {"other_pairs": len(mixed), "other_mismatches": other}
    for kind in ["request", "prefill"] + ([] if eager else ["arrival"]):
        s = requests(rows, "stock", right, kind)
        assert s["wall"]["processes"] == 5 and s["pairs"] == s["wall"]["n"] * 5 * (
            6 if kind == "prefill" else 3
        )
        out[kind] = s
    out["ranks"], out["launches"] = ranks(rows)
    assert len(out["ranks"]) > 0
    out["gates"] = {}
    for a in ("stock", right):
        x = [v for v in profiles(rows) if v["label"] == a]
        out["gates"][a] = {
            key: sum(s[key] for s in x)
            for key in ("total", "selected", "gate_us", "kernels_us")
        }
    return out


def service(rows):
    match = defaultdict(dict)
    lat = defaultdict(list)
    throughput = defaultdict(list)
    pcts = defaultdict(list)
    for r in rows:
        if r["kind"] == "ready":
            continue
        assert len(r["rows"]) == r["b"]
        for v in r["rows"]:
            assert v["end"] >= v["last"] >= v["first"] >= v["send"]
        if r["kind"] == "warm":
            continue
        k = r["kind"]
        a = r["arm"]
        p = r["p"]
        for x in r["rows"]:
            match[k, p, r["rep"], x["i"]][a] = (x["prompt"], x["output"])
            for name in ["ttft", "tpot", "latency"]:
                lat[k, a, p, name].append(x[name])
                pcts[k, a, name].append(x[name])
            pcts[k, a, "start_lag"].append(x["send"] - x["planned"])
        throughput[k, a, p].append(1e6 * r["b"] * r["n"] / r["us"])
    output = {}
    for k in ["single", "fixed", "burst"]:
        q = [s for h, s in match.items() if h[0] == k]
        assert len(q) == {"single": 20, "fixed": 320, "burst": 640}[k]
        assert all(len(s) == 2 and len({x[0] for x in s.values()}) == 1 for s in q)
        result = output[k] = dict(
            request_pairs=len(q), different=sum(len(set(x.values())) > 1 for x in q)
        )
        for name in ("ttft", "tpot", "latency", "throughput"):
            samples = []
            for p in range(1, 6):
                vals = [
                    med(
                        throughput[k, a, p]
                        if name == "throughput"
                        else lat[k, a, p, name]
                    )
                    for a in ["stock", "patched"]
                ]
                samples.append(
                    (
                        p,
                        k,
                        vals[1] / vals[0]
                        if name == "throughput"
                        else vals[0] / vals[1],
                    )
                )
            result[name] = summary(samples)
        for arm in ["stock", "patched"]:
            result[arm] = {
                name: [quantile(pcts[k, arm, name], q) for q in (0.5, 0.95, 0.99)]
                for name in ["ttft", "tpot", "latency", "start_lag"]
            }
            result[arm]["tok_s"] = med(med(throughput[k, arm, p]) for p in range(1, 6))
    return output
