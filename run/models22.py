"""Model-level outcomes. Use per-batch medians then per-process geometric means."""

from stats22 import defaultdict, med, summary
import math, re


def quantile(a, q):
    a = sorted(a)
    if not a:
        return None
    return a[max(0, math.ceil(q * len(a)) - 1)]


def latency(r):
    return {
        "wall": r["us"],
        "ttft": med(r["ttft"]),
        "tokens_s": 1e6 * r["b"] * r["n"] / r["us"],
        "requests_s": 1e6 * r["b"] / r["us"],
        **(
            {"tpot": med(r["tpot"]), "decode": med(r["tpot"]) * (r["n"] - 1)}
            if r["tpot"]
            else {}
        ),
    }


def requests(rows, left, right, kind):
    g = defaultdict(lambda: defaultdict(list))
    pair = defaultdict(list)
    samples = defaultdict(list)
    for r in rows:
        if r["kind"] != kind or r["label"] not in (left, right):
            continue
        shape = (r["b"], r["s"], r["n"])
        pair[r["proc"], shape, r["rep"], r.get("aa", -1)].append(
            (r["prompt"], r["token_hash"])
        )
        g[r["proc"], shape][r["label"]].append((r.get("aa", -1), latency(r)))
        samples[shape, r["label"]].append(r)
    mismatch = [z for z, h in pair.items() if len(h) != 2 or len(set(h)) != 1]
    results = defaultdict(list)
    for (p, shape), v in g.items():
        x, y = v[left], v[right]
        assert len(x) == len(y)
        for k in x[0][1]:
            a, b = (med(row[k] for _, row in w) for w in (x, y))
            results[k].append((p, shape, b / a if k.endswith("_s") else a / b))
        if kind == "prefill":
            results["aa"].append(
                (
                    p,
                    shape,
                    med(j["wall"] for i, j in x if not i)
                    / med(j["wall"] for i, j in x if i),
                )
            )
    detail = []
    for (shape, arm), a in sorted(samples.items()):
        d = dict(b=shape[0], s=shape[1], n=shape[2], arm=arm, count=len(a))
        for key in latency(a[0]):
            vals = (
                [v for r in a for v in r[key]]
                if key in ("ttft", "tpot")
                else [latency(r)[key] for r in a]
            )
            d[key] = med(vals)
            if key in ("ttft", "tpot", "wall"):
                for i in [95, 99]:
                    d[key + str(i)] = quantile(vals, i / 100)
            if arm == right:
                d["ratio_" + key] = med(z for _, s, z in results[key] if s == shape)
        detail.append(d)
    return dict(
        pairs=len(pair),
        mismatch=[str(z) for z in mismatch],
        by_shape=detail,
        **{k: summary(a) for k, a in results.items()},
    )


def profiles(rows):
    summary = []
    for r in rows:
        if r["kind"] != "profile":
            continue
        for rank, trace in enumerate(r["trace"]):
            gates = [row for row in trace if "topkGating" in row[0]]
            hit = [
                row
                for row in gates
                if re.search(r"ScoringFunc\)0, true, false", row[0])
            ]
            relevant = [
                row
                for row in trace
                if re.search(
                    r"fp4|nvjet|nvf4|blockscaled|topkGating|fp8_gemm_kernel",
                    row[0],
                    re.I,
                )
            ]
            summary.append(
                dict(
                    p=r["proc"],
                    b=r["b"],
                    s=r["s"],
                    label=r["label"],
                    rank=rank,
                    total=sum(x[3] for x in gates),
                    selected=sum(x[3] for x in hit),
                    gate_us=sum(x[4] for x in gates),
                    kernels_us=sum(x[4] for x in trace),
                    evidence=relevant[:20],
                )
            )
    return summary
