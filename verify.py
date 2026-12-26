"""Recalculate paired request and eager results from the individual observations. Python 3.11+."""

import csv
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent / "data"
median = st.median


def read(label):
    with (root / f"{label}.csv").open() as f:
        return list(csv.DictReader(f))


def check(row, **values):
    for key, expected in values.items():
        assert math.isclose(float(row[key]), expected, abs_tol=1e-8), (
            row,
            key,
            expected,
        )


def metrics(ratios):
    n = len(ratios)
    logs = [math.log(r) for r in ratios]
    ci = {6: 2.57058, 5: 2.77645}[n] * st.stdev(logs) / math.sqrt(n)
    return dict(
        low=math.exp(st.mean(logs) - ci),
        high=math.exp(st.mean(logs) + ci),
        speed=median(1 / r for r in ratios),
        pct=100 * (median(ratios) - 1),
        wins=sum(r < 1 for r in ratios),
    )


def http():
    calls = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    outputs = defaultdict(dict)
    for r in read("http"):
        k = (r["device"], r["group"], r["case"])
        burst = (r["block"], r["burst"])
        ms = (float(r["end_us"]) - float(r["send_us"])) / 1000
        assert ms > 0
        calls[k][r["arm"]][burst].append(ms)
        item = outputs[(k, burst, r["request"])]
        assert r["arm"] not in item
        item[r["arm"]] = (
            r["prompt_hash"],
            r["input_len"],
            r["output_len"],
            r["output_hash"],
        )
    different = Counter()
    for ((device, p, case), burst, i), item in outputs.items():
        assert set(item) == set("APF") and len({v[:-1] for v in item.values()}) == 1
        if case in ("decode1", "decode2"):
            arch = device.split("-")[0]
            different[arch, "n"] += 1
            for arm in "PF":
                different[arch, arm] += int(item[arm][-1] != item["A"][-1])
    paired = defaultdict(list)
    seen = set()
    for r in read("triplets"):
        k = r["gpu"], r["p"], r["case"]
        sample = calls[k]
        a, p, f = [median(median(g) for g in sample[t].values()) for t in "APF"]
        compare = r["comparison"]
        baseline, value = {
            "P/A": (a, p),
            "F/A": (a, f),
            "F/P": (p, f),
            "F/stock": (math.sqrt(a * p), f),
        }[compare]
        check(
            r,
            A=a,
            P=p,
            F=f,
            baseline=baseline,
            delta=value - baseline,
            ratio=value / baseline,
            speed=baseline / value,
        )
        assert (k, compare) not in seen
        seen.add((k, compare))
        paired[k[0].split("-")[0], k[2], compare].append((baseline, value))
    assert len(seen) == len(calls) * 4 == 288
    print(
        "Device   case        stock ms   F ms    delta ms   speed  wins   log-ratio 95% CI as latency change"
    )
    for r in read("summary"):
        xs = paired.pop((r["gpu"], r["case"], r["comparison"]))
        assert len(xs) == 6
        delta = median(y - x for x, y in xs)
        m = metrics([y / x for x, y in xs])
        check(r, n=len(xs), delta=delta, **m)
        if r["comparison"] == "F/stock":
            print(
                f"{r['gpu']:8} {r['case']:11} {median(x for x, y in xs):8.3f} {median(y for x, y in xs):8.3f} {delta:9.3f} {m['speed']:7.4f} {m['wins']:3}/6    [{100 * (m['low'] - 1):+.2f}%, {100 * (m['high'] - 1):+.2f}%]"
            )
    assert not paired
    for device in ("H100", "H200"):
        assert different[device, "n"] == 36
        print(
            device,
            "different long continuations vs A (F, P, total)",
            *(different[device, i] for i in ["F", "P", "n"]),
        )


def eager():
    calls = defaultdict(lambda: defaultdict(list))
    items = defaultdict(dict)
    for r in read("eager_calls"):
        key = r["b"], r["s"], r["n"]
        calls[key][r["p"], r["arm"]].append(float(r["us"]) / 1000)
        d = items[key, r["p"], r["rep"]]
        assert r["arm"] not in d
        d[r["arm"]] = (r["prompt_hash"], r["output_hash"])
    assert all(set(g) == {"A", "F"} and g["A"] == g["F"] for g in items.values())
    assert sum(int(k[0]) for k, p, rep in items) == 1440
    assert len(calls) == 25
    for row in read("eager"):
        c = calls.pop((row["b"], row["s"], row["n"]))
        xs = [tuple(median(c[str(i), t]) for t in "AF") for i in range(1, 6)]
        check(
            row,
            pairs=len(xs),
            delta=median(f - a for a, f in xs),
            **metrics([f / a for a, f in xs]),
        )
    assert not calls
    print("Eager verified for 25 shapes, 5 pairs and 1,440 sequences")


def quality():
    batches = read("wiki")

    def total(k):
        return sum(float(t[k]) for t in batches)

    n = total("tokens")
    assert n == 30720 and len(batches) == 40
    a, f, kl = [total(k) / n for k in ["nll_a", "nll_e", "kl_sum"]]
    check(
        read("quality")[0],
        tokens=n,
        delta=f - a,
        nll_a=a,
        nll_f=f,
        ppl_a=math.exp(a),
        ppl_f=math.exp(f),
        kl=kl,
        changes=total("top_changes"),
        ties=total("ties"),
        agreement=1 - total("top_changes") / n,
    )
    print(
        f"WikiText-2 delta NLL {f - a:+.7f}, KL {kl:.7f}, top-1 changes {int(total('top_changes'))}"
    )
    for arm in "APF":
        rows = [r for r in read("quiz") if r["arm"] == arm]
        assert len(rows) == 24
        print(
            arm,
            "exact matches",
            dict(Counter(r["family"] for r in rows if r["exact"] == "True")),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that checks are enabled.")
    http()
    eager()
    quality()
