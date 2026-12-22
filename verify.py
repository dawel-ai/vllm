# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks and recomputation of the main PR results from per-process records."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import geometric_mean as gm
from statistics import median

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
P = range(1, 6)


def table(name):
    with (ROOT / "tables" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def read(path):
    with gzip.open(RAW / path, "rt") as f:
        return list(map(json.loads, f))


def summary(label, values, expected=None):
    assert values and all(len(t) == 5 for t in values)
    runs = list(map(gm, zip(*values)))
    mid = median(runs)
    worst = min(map(median, values))
    losses = sum(median(y) < 1 / 1.02 for y in values)
    if expected is not None:
        assert len(values) == int(expected["n"])
        assert all(
            abs(r - float(expected[f"r{i}"])) < 6e-8 for i, r in enumerate(runs, 1)
        )
        assert abs(worst - float(expected["worst"])) < 6e-8
        assert losses == int(expected["slower2"])
    print(
        f"{label:<38} n={len(values):4}  {mid:.6f}x  [{min(runs):.6f}, {max(runs):.6f}]  worst={worst:.5f}  >2% slower={losses}"
    )
    return mid


def active(key):
    t, h, k, _, r, _ = key
    return (
        2048 <= h <= 8192
        and not h % 8
        and t * h <= 65536
        and (
            (r == "plain" and 6 <= k <= 16)
            or (r in ("ep", "i64") and k in (6, 8, 9, 16))
        )
    )


def kernel(device, phase, count, flagged=None):
    rows = defaultdict(dict)
    for p in P:
        trial = read(f"{device}/{phase}-{p}.jsonl.gz")
        assert len(trial) == len({tuple(z["shape"]) for z in trial}) == count
        for z in trial:
            for metric in ("graph", "eager"):
                if metric in z:
                    measurements = {k: median(v) for k, v in z[metric].items()}
                    assert min(measurements.values()) > 0
                    if "stock" in measurements:
                        measurements["fast"] = min(
                            measurements["stock"], measurements["wheel"]
                        )
                    rows[metric, tuple(z["shape"])][p] = measurements
    cases = set()

    def ratios(d, base, arm):
        return [d[p][base] / d[p][arm] for p in P]

    if phase == "confirm":
        for variant in ("prior", "fixed"):
            summary(
                "B200 mask sweep " + variant,
                [
                    ratios(d, "wheel", variant)
                    for (m, k), d in rows.items()
                    if m == "graph"
                ],
            )
        return
    if phase in ("final", "large"):
        for base in ("wheel", "stock", "fast"):
            for (m, k), d in rows.items():
                if median(ratios(d, base, "release")) < 1 / 1.02:
                    cases.add((k, base))
        for z in table("final"):
            if z["gpu"] != device or z["arm"] != "release" or z["stage"] != phase:
                continue
            group = z["group"]
            if not (
                group == "primary"
                or (group in ("all", "active", "B200_target") and z["base"] == "wheel")
                or (phase == "large" and group == "all")
            ):
                continue
            vals = []
            for (metric, key), d in rows.items():
                if metric != z["metric"]:
                    continue
                t, h, k, dt, r, live = key
                if group == "active" and not active(key):
                    continue
                if group == "B200_target" and not (
                    t == 1
                    and h in (2304, 4096)
                    and k == 16
                    and dt == "fp"
                    and r == "ep"
                    and live >= 0
                ):
                    continue
                if group == "primary" and not (
                    t in (1, 2, 4, 8)
                    and h in (2048, 3072, 4096, 5120, 7168, 8192)
                    and k in (2, 4, 6, 8, 9, 10, 16)
                    and r in ("plain", "ep")
                    and live == -1
                ):
                    continue
                vals.append(ratios(d, z["base"], "release"))
            if vals:
                summary(
                    " ".join((device, phase, z["metric"], group, z["base"])), vals, z
                )
        return cases
    assert flagged and flagged <= {k for _, k in rows}
    for z in table(phase + "-summary"):
        if z["group"] not in ("flagged", "active", "native"):
            continue
        metric = z.get("metric", "graph")
        vals = []
        for (m, k), d in rows.items():
            if m != metric:
                continue
            if z["group"] == "flagged" and k not in flagged:
                continue
            if z["group"] == "active" and not active(k):
                continue
            if z["group"] == "native" and active(k):
                continue
            vals.append(ratios(d, z["base"], z["arm"]))
        summary(" ".join((phase, metric, z["group"], z["base"], z["arm"])), vals, z)


def built():
    times = defaultdict(dict)
    for a in ["stock", "patch"]:
        with gzip.open(RAW / f"unit/tests-{a}.json.gz", "rt") as f:
            tests = json.load(f)
            assert (
                tests["code"] == 0
                and len(tests["cases"]) == 200
                and all(x[1] == "passed" for x in tests["cases"])
            )
            assert tests["sha"] == next(
                x["lib"] for x in table("builds") if x["arm"] == a
            )
        for p in P:
            with gzip.open(RAW / f"bench/bench-{a}-{p}.csv.gz", "rt") as f:
                cases = list(csv.DictReader(f))
                assert len(cases) == 480
                for z in cases:
                    key = tuple(int(z[x]) for x in ("t", "h", "k")) + (
                        z["dtype"],
                        "ep" if z["ep"] == "1" else "plain",
                        -1,
                    )
                    for metric in ["graph_us", "eager_us"]:
                        times[metric, key][p, a] = float(z[metric])
    for z in table("bench"):
        vals = []
        for (metric, k), d in times.items():
            if z["metric"] != metric:
                continue
            groups = ["all", "active" if active(k) else "native"]
            if active(k):
                groups.append(k[4] + "_active")
            if z["group"] in groups:
                vals.append([d[p, "stock"] / d[p, "patch"] for p in P])
        summary("installed " + z["metric"] + " " + z["group"], vals, z)
    for p in P:
        ranks = []
        for rank in (0, 1):
            x, y = [
                read(f"collective/check-{a}-{p}-{rank}.jsonl.gz")
                for a in ("stock", "patch")
            ]
            assert x == y and len(x) == 90
            ranks.append(x)
        for a, b in zip(*ranks):
            assert (
                a["combined"] == b["combined"]
                and a["live"] + b["live"] == a["valid"] == b["valid"]
            )
    print("Verified 200 cases per build and 450 paired distributed checks.")


def requests(mode, prefix):
    results = defaultdict(dict)
    reductions = defaultdict(dict)
    observations = timed = 0
    for p in P:
        a, b = [
            read(f"requests/{mode}-{p}-{arm}.jsonl.gz") for arm in ["stock", "patch"]
        ]
        assert a[0]["opts"] == b[0]["opts"]
        assert (
            a[0]["revision"]
            == b[0]["revision"]
            == "d206ba732169f29bb77fbf80fc2c4b81d4d30782"
        )
        for rec, arm in [(a, "stock"), (b, "patch")]:
            assert (
                rec[-1]["kind"] == "done" and rec[0]["p"] == p and rec[0]["arm"] == arm
            )
            assert len(rec[1]["rank_info"]) == 2 and all(
                t["so"] == next(x["lib"] for x in table("builds") if x["arm"] == arm)
                for t in rec[1]["rank_info"]
            )
        for x, y in zip(a, b, strict=True):
            assert (x["kind"], x.get("b"), x.get("rep"), x.get("output")) == (
                y["kind"],
                y.get("b"),
                y.get("rep"),
                y.get("output"),
            )
            if x["kind"] == "timed":
                timed += 1
                for z, arm in [(x, "stock"), (y, "patch")]:
                    ttft, decode = zip(*z["metrics"])
                    for key, value in [
                        ("wall_ms", z["wall_ns"] / 1e6),
                        ("ttft_ms", median(ttft) / 1e3),
                        ("decode_ms_per_token", median(decode) / 1e3 / (z["n"] - 1)),
                    ]:
                        results[key, z["b"]][p, arm, z["rep"]] = value
            if x["kind"] == "routes":
                for u, v in zip(x["observations"], y["observations"], strict=True):
                    assert (
                        u["routes"] == v["routes"]
                        and u["valid_input"] == v["valid_input"]
                    )
                    observations += len(u["routes"])
                    reductions[x["b"], u["rank"]][p] = median(u["sum_us"]) / median(
                        v["sum_us"]
                    )
            if x["kind"] == "profile":
                for z in [x, y]:
                    for rank in z["profiles"]:
                        assert sum(
                            len(j["ns"])
                            for j in rank["records"]
                            if "moe_sum" in j["symbol"]
                        ) == (0 if mode == "engine" else 192)
    assert timed == (45 if mode == "probe" else 125)
    if mode == "probe":
        assert observations == 2880
        summary("EP layer 25", [[d[p] for p in P] for d in reductions.values()])
    print(mode, "matched timed batches", timed)
    for z in table(prefix + "requests"):
        if z["b"] != "overall":
            continue
        inputs = []
        for (metric, batch), times in results.items():
            if metric != z["metric"]:
                continue

            def med(p, a):
                return median(
                    times[p, a, i] for i in range(3 if mode == "probe" else 5)
                )

            inputs.append([med(p, "stock") / med(p, "patch") for p in P])
        summary(mode + " " + z["metric"], inputs, z)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    for row in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, f = row.split("  ", 1)
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f
    kernel("B200", "confirm", 932)
    kernel("H100", "final", 2431)
    flagged = kernel("B200", "final", 2431) | kernel("B200", "large", 1176)
    individual = {k for k, ref in flagged if ref != "fast"}
    union = {k for k, ref in flagged}
    assert len(individual) == 56 and len(union) == 74
    kernel("B200", "audit", 100, individual)
    kernel("B200", "envelope", 103, union)
    built()
    for mode, prefix in [("engine", ""), ("tp", "tp-"), ("probe", "triton-")]:
        requests(mode, prefix)
