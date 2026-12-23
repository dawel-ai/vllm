"""Repeat the comparisons with Python 3.13. No CUDA, third-party packages or network."""

import hashlib, json, gzip, sys, csv, io
from pathlib import Path
from statistics import median

base = Path(__file__).resolve().parent
sys.path.insert(0, str(base / "run"))
import replay

if not __debug__:
    raise RuntimeError("Run with assertions enabled")


def checksum(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def report():
    files, m = replay.generate()

    def table(name):
        return list(csv.DictReader(io.StringIO(files[name + ".csv"])))

    for dev in ("H100", "B200", "B200b"):
        meta = json.loads((base / "raw" / dev / "meta.json").read_text())
        x = m["routing"][dev]
        binaries = meta["builds"]
        for tag, lib in [("A", "stock"), ("B", "patched"), ("C", "stock")]:
            assert x["hashes"][tag] == binaries[lib]["library"]
        ratios = x["ratios"]
        print(dev)
        for key in (
            "primary/graph",
            "hit/graph",
            "hit/op",
            "hit/full",
            "fallback/op",
            "fallback/graph",
        ):
            name = "pinned/" + key + "/ab"
            if name not in ratios:
                continue
            v = ratios[name]
            print(
                f"  {key:<18} {v['n']:2} shapes   {v['gm']:.5f}x  [{v['lo']:.5f}, {v['hi']:.5f}]   worst {v['worst']:.5f}x"
            )
        print(
            "  Slow in all five process sets (>2% vs A / vs A and C)",
            len(x["paired_losses"]),
            len(x["both_losses"]),
        )
        for group in ["topk", "rotation"]:
            rr = [
                r
                for r in table(group)
                if r["group"] == "pinned" and r["device"] == dev and r["metric"] == "op"
            ]
            if not rr:
                continue
            (cell,) = [
                r
                for r in rr
                if r["t"] == "1024" and r["dt"] == "fp16" and r["k"] == "4"
            ]
            print(
                f"  {group} T1024 fp16 K4  A/B {float(cell['ab']):.5f}  C/B {float(cell['cb']):.5f}  A/C {float(cell['aa']):.5f}  worst A/B across this set {min(float(r['ab']) for r in rr):.5f}"
            )
        if dev == "B200":
            for r in replay.read(dev, "versus"):
                assert all(
                    r["hashes"][tag] == binaries[lib]["library"]
                    for tag, lib in zip("ABC", ["stock", "patched", "altBuild"])
                )
    path = base / "raw/B200/legacy.jsonl.gz"
    old = {(v["p"], v["arm"]): v for v in map(json.loads, gzip.open(path, "rt"))}
    assert len(old) == 10

    def historical(p):
        a, b = [old[p, k] for k in ["stock", "patched"]]
        assert a["out"] == b["out"]
        return median(a["eager"]["op"]) / median(b["eager"]["op"])

    print(
        "Earlier Eager observation",
        round(median(historical(p) for p in range(1, 6)), 5),
    )
    a = replay.read("B200", "qa")
    assert sum(r.get("rejected", False) for r in a) == 2 and len(a) == 4540
    assert all(r.get("rejected") or r["graph"] == r["eager"] for r in a)
    assert (
        len(set(json.loads((base / "raw/unit/outputs.json").read_text()).values())) == 1
    )
    encoded = "".join(
        json.dumps({k: v for k, v in row.items() if k != "file"}, separators=(",", ":"))
        + "\n"
        for row in a
    )
    digest = hashlib.sha256(encoded.encode()).hexdigest()
    assert set(json.loads((base / "raw/unit/outputs.json").read_text()).values()) == {
        digest
    }
    print("Reconstructed 4,540 records with the digest of both original output files.")
    print("Compared against the CUDA changes from #74535")
    assert not m["prior"]["mismatches"]
    for s in ["primary/graph", "all/graph", "all/op", "all/full"]:
        print(
            " ",
            s,
            "  ".join(
                f"{name} {v['gm']:.5f}" for name, v in m["prior"]["groups"][s].items()
            ),
        )
    graph = [x for x in table("prior") if x["metric"] == "graph"]
    print(
        "  Graph wins over both",
        sum(int(g["wins"]) for g in graph),
        "of",
        5 * len(graph),
    )
    for key, v in m["models"].items():
        assert not v["other_mismatches"]
        for k in ("request", "arrival", "prefill"):
            if k in v:
                assert not v[k]["mismatch"]
        z = v["request"]["wall"]
        print(
            f"{key}  {v['request']['pairs']} batches   {z['gm']:.5f}x [{z['lo']:.5f}, {z['hi']:.5f}]   {100 * (1 / z['gm'] - 1):+.3f}% wall time"
        )
        for name, g in v["gates"].items():
            print(
                f"  {name}   {g['selected']}/{g['total']}   {g['gate_us'] / 1000:.4f} ms summed"
            )
    http = []
    for key, v in m["http"].items():
        assert v["different"] == 0
        z = v["latency"]
        print(
            f"HTTP {key}  {v['request_pairs']} requests   {z['gm']:.5f}x [{z['lo']:.5f}, {z['hi']:.5f}]"
        )
        for p in range(5):
            http.append(
                dict(
                    regime=key,
                    pair=p + 1,
                    **{
                        k: v[k]["pairs"][p]
                        for k in ["latency", "ttft", "tpot", "throughput"]
                    },
                )
            )
    files["http.csv"] = replay.raw_csv(http)
    return files


if __name__ == "__main__":
    files = report()
    for name, body in files.items():
        f = base / "tables" / name
        if "--write" in sys.argv:
            f.write_text(body)
        else:
            assert f.read_bytes() == body.encode(), name
    if "--write" not in sys.argv:
        rows = (base / "SHA256SUMS").read_text().splitlines()
        for row in rows:
            h, fn = row.split("  ", 1)
            assert checksum(base / fn) == h, fn
        print("Matched", len(files), "tables and", len(rows), "file digests.")
