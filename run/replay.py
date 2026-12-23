"""Recalculate all portable results. Python >=3.10, standard library only."""

import csv
import gzip
import json
import io
from pathlib import Path
from collections import defaultdict
import routing
import model_metrics
import compare

base = Path(__file__).resolve().parents[1]


def read(dev, name):
    path = base / "raw" / dev / (name + ".jsonl.gz")
    with gzip.open(path, "rt") as fp:
        rows = list(map(json.loads, fp))
    entry = json.loads((path.parent / "meta.json").read_text())[name]
    assert entry["rc"] == 0 and len(rows) == entry["records"]
    return rows


def portable(o):
    if isinstance(o, float):
        return round(o, 8)
    if isinstance(o, dict):
        return {k: portable(v) for k, v in o.items()}
    if isinstance(o, (tuple, list)):
        return [portable(x) for x in o]
    return o


def raw_csv(items):
    fp = io.StringIO()
    keys = list(dict.fromkeys(k for r in items for k in r))
    out = csv.DictWriter(fp, fieldnames=keys, lineterminator="\n")
    out.writeheader()
    for r in items:
        out.writerow(
            {
                k: json.dumps(v, separators=(",", ":"))
                if isinstance(v, (dict, list))
                else v
                for k, v in r.items()
            }
        )
    return fp.getvalue()


def generate(partial=False):
    results = {"models": {}, "routing": {}}
    tables = defaultdict(list)

    def exists(d, t):
        if not partial:
            return True
        return (base / "raw" / d / (t + ".jsonl.gz")).exists()

    for dev in ("H100", "B200", "B200b"):
        if not exists(dev, "cross"):
            continue
        rows = read(dev, "cross")
        assert len(rows) == 230
        z = routing.analyze(rows)
        cells = z.pop("cells")
        for r in cells:
            tables["topk"].append(dict(device=dev, **r))
        z["outlier"] = [
            r
            for r in cells
            if (r["t"], r["dt"], r["k"], r["mode"]) == (1024, "fp16", 4, "normal")
        ]
        z["losses"] = [r for r in cells if r["ab"] < 1 / 1.02]
        z["paired_losses"] = [r for r in cells if r["bad_ab"] == 5]
        z["both_losses"] = [r for r in cells if r["bad_both"] == 5]
        z["hashes"] = rows[0]["hashes"]
        assert all(r["hashes"] == z["hashes"] for r in rows)
        results["routing"][dev] = z
        if dev != "H100" and exists(dev, "rotation"):
            more = read(dev, "rotation")
            assert len(more) == 78 and len(set(tuple(r["order"]) for r in more)) == 6
            assert all(r["hashes"] == rows[0]["hashes"] for r in more)
            extra = routing.analyze(more, True)
            for v in extra.pop("cells"):
                tables["rotation"].append(dict(device=dev, **v))
            z["rotation"] = extra["ratios"]
    for arm in ("qwen", "coder", "eager"):
        d = "H100"
        if not exists(d, arm):
            continue
        z = model_metrics.model(read(d, arm), "patched", arm == "eager")
        for k in ("request", "prefill", "arrival"):
            if k not in z:
                continue
            for r in z[k].pop("by_shape"):
                tables["batches"].append(dict(experiment=arm, kind=k, **r))
        for key in ["ranks", "launches"]:
            for r in z.pop(key):
                tables[key].append(dict(experiment=arm, **r))
        results["models"][arm] = z
    if exists("H100", "service"):
        results["http"] = model_metrics.service(read("H100", "service"))
    if exists("B200", "versus"):
        results["prior"] = compare.previous(read("B200", "versus"))
        tables["prior"] = results["prior"].pop("cells")
    results = portable(results)
    tables = portable(tables)
    files = {k + ".csv": raw_csv(v) for k, v in tables.items()}
    files["summary.json"] = (
        json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return files, results
