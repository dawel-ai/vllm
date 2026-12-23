"""All comparisons are time(reference)/time(candidate), paired within process."""

from statistics import median as med, geometric_mean as gm
from collections import defaultdict


def summary(a):
    groups = defaultdict(list)
    cells = defaultdict(list)
    for p, id, x in a:
        groups[p].append(x)
        cells[id].append(x)
    if not groups:
        return {}
    assert len(set(map(len, groups.values()))) == 1
    vals = [gm(v) for v in groups.values()]
    s = {i: med(v) for i, v in cells.items()}
    return dict(
        n=len(s),
        processes=len(vals),
        gm=med(vals),
        lo=min(vals),
        hi=max(vals),
        worst=min(s.values()),
        key=str(min(s, key=s.get)),
        loss=sum(x < 1 / 1.02 for x in s.values()),
        best=max(s.values()),
        fast=str(max(s, key=s.get)),
        pairs=vals,
    )
