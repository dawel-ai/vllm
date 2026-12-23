"""Stock A and C run in separate interpreters. B has exactly one change."""

from collections import Counter, defaultdict
from statistics import median as med
from math import sqrt
from itertools import permutations
import sys
import json
from pathlib import Path

from stats22 import summary


def measurements(r):
    t, d, k, m = r["t"], r["d"], r["k"], r["mode"]
    assert r["hashes"]["A"] == r["hashes"]["C"] != r["hashes"]["B"]
    hit = t <= 1024 and m in ("normal", "pad") and k in (4, 8)
    primary = hit and d == "bf16" and k == 8 and t <= 32 and m == "normal"
    pin = r["cpu"] >= 0
    n = 36 if r["focus"] else 18
    vals = {}
    for fn, data in r["data"].items():
        assert Counter(r["sequences"][fn]) == Counter(
            {"".join(seq): n // 6 for seq in permutations("ABC")}
        )
        assert set(data) == set("ABC") and all(len(v) == n for v in data.values())
        if fn in ("graph", "event"):
            vals[fn] = [med(x[0] for x in data[j]) for j in "ABC"]
        else:
            for i, suffix in enumerate(["_submit", ""]):
                vals[fn + suffix] = [med(x[i] for x in data[j]) for j in "ABC"]
    if pin and r["focus"]:
        vals["kernel"] = []
        for j in "ABC":
            trace = r["traces"][j]
            assert len(trace) == 24
            for name, g, b, us in trace:
                assert "topkGating" in name and us > 0
                assert ("ScoringFunc)0, true, false" in name) == (hit and j == "B")
            vals["kernel"].append(med(x[-1] for x in trace))
    yield r["p"], (t, d, k, m), hit, primary, pin, vals


def analyze(rows, rotation=False):
    table = defaultdict(list)
    byshape = defaultdict(list)
    seen = set()
    for r in rows:
        p, sig, hit, primary, pin, vs = next(measurements(r))
        assert (p, sig, pin) not in seen
        seen.add((p, sig, pin))
        group = "pinned" if pin else "free"
        for name, (a, b, c) in vs.items():
            assert min(a, b, c) > 0
            for what, x in [
                ("ab", a / b),
                ("aa", a / c),
                ("cb", c / b),
                ("pooled", sqrt(a * c) / b),
            ]:
                for bucket in (["primary"] if primary else []) + [
                    "hit" if hit else "fallback"
                ]:
                    table[group, bucket, name, what].append((p, sig, x))
            byshape[group, sig, name, hit].append((p, a, b, c))
    cells = []
    for (group, sig, name, hit), src in sorted(byshape.items()):
        src.sort()
        assert [s[0] for s in src] == (
            list(range(6, 12)) if rotation else list(range(1, 6))
        )
        ab = [a / b for _, a, b, c in src]
        cb = [c / b for _, a, b, c in src]
        aa = [a / c for _, a, b, c in src]
        pooled = [sqrt(a * c) / b for _, a, b, c in src]

        def bad(xs):
            return sum(x < 1 / 1.02 for x in xs)

        cells.append(
            dict(
                group=group,
                t=sig[0],
                dt=sig[1],
                k=sig[2],
                mode=sig[3],
                hit=hit,
                metric=name,
                stock_us=med(a for _, a, b, c in src),
                candidate_us=med(b for _, a, b, c in src),
                control_us=med(c for _, a, b, c in src),
                ab=med(ab),
                cb=med(cb),
                aa=med(aa),
                pooled=med(pooled),
                bad_ab=bad(ab),
                bad_cb=bad(cb),
                bad_both=sum(max(x, y) < 1 / 1.02 for x, y in zip(ab, cb)),
                ab_pairs=ab,
                aa_pairs=aa,
                pooled_pairs=pooled,
            )
        )
    return {
        "ratios": {"/".join(key): summary(a) for key, a in table.items()},
        "cells": cells,
    }


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        rows = [
            json.loads(line) for f in Path(arg).glob("*.jsonl") for line in f.open()
        ]
        assert rows
        summary23 = analyze(rows, rotation=min(r["p"] for r in rows) == 6)
        for v in summary23["cells"]:
            if v["metric"] in ("op", "kernel", "full", "graph", "wrapper") and (
                (
                    v["mode"] == "normal"
                    and v["dt"] == "fp16"
                    and v["k"] == 4
                    and v["t"] == 1024
                )
                or v["bad_ab"] >= 5
            ):
                print(
                    v["group"],
                    v["t"],
                    v["dt"],
                    v["k"],
                    v["mode"],
                    v["metric"],
                    *[round(v[n], 4) for n in ("ab", "cb", "aa", "pooled")],
                    v["bad_ab"],
                    v["bad_both"],
                )
        for k in (
            "primary/graph/ab",
            "hit/op/ab",
            "hit/op/aa",
            "hit/graph/ab",
            "hit/full/ab",
            "fallback/op/ab",
        ):
            if "pinned/" + k not in summary23["ratios"]:
                continue
            v = summary23["ratios"]["pinned/" + k]
            print(
                k,
                *[round(v[n], 4) for n in ("gm", "lo", "hi", "worst")],
                v["loss"],
                v["key"],
            )
