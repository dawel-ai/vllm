"""Offline summaries of paired, independent processes. Standard library only."""

from pathlib import Path
from collections import defaultdict
import json, gzip, math, statistics as st, csv

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "results"
out.mkdir(exist_ok=True)
data = {
    f.name.split(".")[0]: json.loads(gzip.decompress(f.read_bytes()))
    for f in sorted((ROOT / "data").glob("*.json.gz"))
}
order = ["", "PAF", "FPA", "AFP", "APF", "FAP", "PFA"]
med = st.median
avg = st.mean
T95 = [
    None,
    12.7062,
    4.30265,
    3.18245,
    2.77645,
    2.57058,
    2.44691,
    2.36462,
    2.306,
    2.26216,
    2.22814,
    2.20099,
    2.17881,
]


def write(table, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (out / (table + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, keys, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 9) if isinstance(v, float) else v for k, v in row.items()}
            )


def p95(x):
    return st.quantiles(x, n=20, method="inclusive")[-1] if len(x) > 1 else x[0]


def ratios(rows):
    r = [x["ratio"] for x in rows]
    lr = [math.log(z) for z in r]
    n = len(r)
    z = avg(lr)
    margin = None if n < 2 else T95[n - 1] * st.stdev(lr) / math.sqrt(n)
    loo = [med(r[:i] + r[i + 1 :]) for i in range(n)] if n > 1 else []
    return dict(
        n=n,
        delta=med(t["delta"] for t in rows),
        pct=100 * (med(r) - 1),
        speed=med(1 / x for x in r),
        geomean=math.exp(z),
        low=None if margin is None else math.exp(z - margin),
        high=None if margin is None else math.exp(z + margin),
        min_r=min(r),
        max_r=max(r),
        wins=sum(v < 1 for v in r),
        abs_pct=med(abs(v - 1) * 100 for v in r),
        abs_ms=med(abs(t["delta"]) for t in rows),
        loo_low=min(loo, default=None),
        loo_high=max(loo, default=None),
    )


def sample(x):
    n = x["n"]
    assert n == len(x["tokens"]) == sum(m for t, m in x["chunks"])
    y = dict(
        request=(x["end"] - x["send"]) / 1000,
        ttft=(x["first"] - x["send"]) / 1000,
        tail=(x["end"] - x["last"]) / 1000,
        send=x["send"] / 1000,
    )
    if n > 1:
        y["tpot"] = (x["last"] - x["first"]) / 1000 / (n - 1)
    return y


def groupby(rows, keys):
    d = defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in keys)].append(r)
    return [(dict(zip(keys, key)), rs) for key, rs in sorted(d.items())]


def http():
    detail = []
    block = []
    sched = []
    hist = []
    checks = []
    primary = {}
    for gpu, d in data.items():
        for tag, rows in d.items():
            if not tag.startswith("h") or rows[-1]["kind"] != "done":
                continue
            p = int(tag[1])
            arm = tag[2]
            meta = dict(gpu=gpu, p=p, arm=arm, position=order[p].index(arm) + 1)
            mem = defaultdict(list)
            raw = defaultdict(list)
            hh = defaultdict(list)
            for t in rows:
                if t["kind"] == "batch":
                    k = t["block"]
                    xs = t["groups"]
                    for role in ["api", "client", "engine"]:
                        v = [b - a for a, b in zip(t["before"][role], t["after"][role])]
                        sched.append(
                            dict(
                                **meta,
                                block=k,
                                role=role,
                                runtime_ms=v[0] / 1e6,
                                runqueue_ms=v[1] / 1e6,
                                slices=v[2],
                                voluntary=v[3],
                                involuntary=v[4],
                                migrations=v[5],
                                threads=t["after"][role][-1],
                                cpu_mhz=t["before"]["mhz"],
                                load=t["before"]["load"],
                                duration_ms=(t["after"]["t"] - t["before"]["t"]) / 1e6,
                            )
                        )
                    ismain = k.startswith("primary") and k != "primary512"
                    if ismain:
                        us = [sample(x["rows"][0])["request"] for x in xs]
                        block.append(
                            dict(
                                **meta, block=k, n=len(us), median=med(us), p95=p95(us)
                            )
                        )
                    for x in xs:
                        label = x["case"]
                        key = (
                            "short"
                            if ismain
                            else k + "_" + label
                            if k in ["previous", "naturalLong"]
                            else k
                        )
                        z = [sample(r) for r in x["rows"]]
                        for m in z[0]:
                            mem[key, m].append(med(v[m] for v in z))
                        raw[key].append(
                            [
                                (r["prompt"], r["s"], r["n"], r["tokens"])
                                for r in x["rows"]
                            ]
                        )
                if t["kind"] == "history":
                    for x in t["groups"]:
                        hh[x["name"], x["ms"]].append(x)
            for (prev, wait), xs in hh.items():
                assert len({x["target"]["prompt"] for x in xs}) == 1
                ts = [sample(x["target"]) for x in xs]
                hist.append(
                    dict(
                        **meta,
                        prev=prev,
                        wait=wait,
                        n=len(ts),
                        gap=med(x["actual_us"] / 1000 for x in xs),
                        request=med(t["request"] for t in ts),
                        ttft=med(t["ttft"] for t in ts),
                        tail=med(t["tail"] for t in ts),
                    )
                )
                for m in ("ttft", "request"):
                    mem[f"hist{wait}{prev}", m] = [z[m] for z in ts]
            for (key, m), xs in mem.items():
                detail.append(
                    dict(
                        **meta,
                        case=key,
                        metric=m,
                        n=len(xs),
                        p50=med(xs),
                        p95=p95(xs),
                        first=med(xs[: len(xs) // 2]) if len(xs) > 1 else None,
                        last=med(xs[len(xs) // 2 :]),
                    )
                )
            primary[gpu, p, arm] = raw
    triples = []
    for key, rows in groupby(detail, ["gpu", "p", "case", "metric"]):
        if len(rows) != 3:
            continue
        u = key["gpu"]
        p = key["p"]
        k = key["case"]
        aa = {r["arm"]: r["p50"] for r in rows}
        a, b, f = [aa[i] for i in "APF"]
        assert len({t["n"] for t in rows}) == 1
        if key["metric"] == "request" and not k.startswith("hist"):
            a0, p0, f0 = [
                [r for trial in primary[u, p, i][k] for r in trial] for i in "APF"
            ]
            assert [x[:3] for x in a0] == [x[:3] for x in p0] == [x[:3] for x in f0]
            diff = lambda x, y: sum(t[3] != v[3] for t, v in zip(x, y))
            checks.append(
                dict(
                    gpu=u,
                    p=p,
                    case=k,
                    n=len(a0),
                    PA=diff(a0, p0),
                    FA=diff(a0, f0),
                    FP=diff(p0, f0),
                )
            )
        if min(a, b, f) <= 0:
            continue
        for what, base, actual in [
            ("P/A", a, b),
            ("F/A", a, f),
            ("F/P", b, f),
            ("F/stock", math.sqrt(a * b), f),
        ]:
            triples.append(
                dict(
                    **key,
                    order=order[p],
                    comparison=what,
                    A=a,
                    P=b,
                    F=f,
                    baseline=base,
                    delta=actual - base,
                    ratio=actual / base,
                    speed=base / actual,
                )
            )
    write("process", detail)
    write("blocks", block)
    write("history", hist)
    write("scheduler", sched)
    write("outputs", checks)
    write("triplets", triples)
    summary = []
    for by in (
        ["gpu", "case", "metric", "comparison"],
        ["arch", "case", "metric", "comparison"],
    ):
        for key, rs in groupby(
            [dict(t, arch=t["gpu"].split("-")[0]) for t in triples], by
        ):
            if "arch" in key:
                key["gpu"] = key.pop("arch")
            summary.append(dict(**key, **ratios(rs)))
    write("summary", summary)
    return summary
