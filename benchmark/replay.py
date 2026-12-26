"""Summarize one local GPU's complete benchmark runs using the locked estimator."""

import json
import sys
from pathlib import Path

import recompute as stats


def main():
    d = {}
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("out")
    for i, order in enumerate(stats.order[1:], 1):
        tags = [f"h{i}{arm}" for arm in order]
        files = [base / (k + ".jsonl") for k in tags]
        if not any(f.exists() for f in files):
            continue
        if not all(f.exists() for f in files):
            raise ValueError(f"Incomplete group {i}")
        for tag, f in zip(tags, files):
            rows = [json.loads(line) for line in f.read_text().splitlines()]
            assert rows[-1]["kind"] == "done"
            assert rows[0]["arm"] == tag[-1] and rows[0]["p"] == i
            d[tag] = rows
        for key in ("hash", "sets"):
            assert all(d[tag][0][key] == d[tags[0]][0][key] for tag in tags)
        for key in ("utils", "plans", "backend"):
            assert d[f"h{i}A"][0][key] == d[f"h{i}P"][0][key]
    assert d, "No complete h1..h6 triplets found"
    stats.data = {"GPU-0": d}
    stats.out = Path("summary")
    stats.out.mkdir(exist_ok=False)
    for row in stats.http():
        if (
            row["gpu"] == "GPU"
            and row["case"]
            in ("short", "decode1", "decode2", "primary512", "natural","five","middle")
            and row["metric"] == "request"
        ):
            print(
                row["case"],
                row["comparison"],
                row["n"],
                "groups",
                round(row["delta"], 4),
                "ms",
                round(row["speed"], 4),
                "x",
            )


if __name__ == "__main__":
    main()
