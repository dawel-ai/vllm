from collections import defaultdict
from statistics import median as med
from stats22 import summary


def previous(rows):
    broken = []
    comparisons = defaultdict(list)
    for r in rows:
        sig = r["t"], r["d"], r["k"]
        if "mismatch" in r:
            broken.append([r["p"], *sig])
            continue
        assert len(set(r["hashes"].values())) == 3
        for name in ("graph", "op", "full", "wrapper", "kernel"):
            if name == "kernel":
                if not r["traces"]["A"]:
                    continue
                a, b, c = (med(v[-1] for v in r["traces"][j]) for j in "ABC")
            else:
                a, b, c = (med(v[-1] for v in r["data"][name][j]) for j in "ABC")
            for group in ["all"] + (
                ["primary"] if sig[0] <= 32 and sig[1:] == ("bf16", 8) else []
            ):
                comparisons[group, name].append((r["p"], sig, a, b, c))
    valid = {}
    cells = []
    for (group, name), vals in comparisons.items():
        signatures = {sig for p, sig, *_ in vals}
        ok = {
            sig for sig in signatures if len({p for p, s, *_ in vals if s == sig}) == 5
        }
        if not ok:
            continue
        if group == "all":
            for sig in sorted(ok):
                raw = sorted((p, a, b, c) for p, shape, a, b, c in vals if shape == sig)
                assert [p for p, *_ in raw] == [1, 2, 3, 4, 5]
                cells.append(
                    dict(
                        t=sig[0],
                        dt=sig[1],
                        k=sig[2],
                        metric=name,
                        stock_us=med(a for p, a, b, c in raw),
                        candidate_us=med(b for p, a, b, c in raw),
                        prior_us=med(c for p, a, b, c in raw),
                        ab=med(a / b for p, a, b, c in raw),
                        ac=med(a / c for p, a, b, c in raw),
                        cb=med(c / b for p, a, b, c in raw),
                        strongest=med(min(a, c) / b for p, a, b, c in raw),
                        wins=sum(b < min(a, c) for p, a, b, c in raw),
                    )
                )
        valid[group + "/" + name] = {
            k: summary(
                [(p, sig, ratio(a, b, c)) for p, sig, a, b, c in vals if sig in ok]
            )
            for k, ratio in [
                ("stock/ours", lambda a, b, c: a / b),
                ("stock/prior", lambda a, b, c: a / c),
                ("prior/ours", lambda a, b, c: c / b),
                ("stronger/ours", lambda a, b, c: min(a, c) / b),
            ]
        }
    return dict(mismatches=broken, groups=valid, cells=cells)
