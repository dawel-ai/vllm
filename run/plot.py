"""Generate the vector figures from the recomputed tables with the standard library."""

from pathlib import Path
from html import escape
import csv, json

root = Path(__file__).resolve().parents[1] / "tables"
stats = json.loads((root / "summary.json").read_text())
ink = "#132d46"
slate = "#486176"
gray = "#60758b"
gold = "#a55c08"
green = "#04776b"
red = "#be4233"


def text(x, y, s, size=17, color=ink, bold=False, align="start"):
    parts.append(
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{650 if bold else 400}" text-anchor="{align}">{escape(str(s))}</text>'
    )


def line(x1, y1, x2, y2, color="#dce5ea", width=1):
    parts.append(
        f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
    )


def rect(x, y, w, h, color):
    parts.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}" rx="2"/>'
    )


def circle(x, y, r, color):
    parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')


def finish(name, h):
    begin = f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{h}" viewBox="0 0 1040 {h}" font-family="Arial, Helvetica, sans-serif"><rect width="100%" height="100%" fill="#ffffff"/>'
    (root / (name + ".svg")).write_text(begin + "\n" + "\n".join(parts) + "\n</svg>\n")


parts = []
text(30, 38, "B200  /  CUDA Graph replay", 25, bold=True)
text(
    30,
    70,
    "BF16 softmax  ·  128 experts  ·  K = 8  ·  microseconds per call  ·  lower is better",
    18,
    slate,
)
rows = [
    r
    for r in csv.DictReader((root / "prior.csv").open())
    if r["metric"] == "graph"
    and r["dt"] == "bf16"
    and r["k"] == "8"
    and int(r["t"]) <= 32
]
assert len(rows) == 6
for i, (name, c) in enumerate(
    [("Upstream", gray), ("#74535", gold), ("This change", green)]
):
    rect(34 + i * 185, 95, 18, 16, c)
    text(61 + i * 185, 109, name, 17, c, True)
text(1006, 109, "Paired speed vs #74535", 16, green, True, "end")
for j in range(5):
    x = 144 + 160 * j
    line(x, 142, x, 400)
    text(x, 136, str(j), 15, slate, False, "middle")
for i, r in enumerate(rows):
    y = 162 + i * 43
    text(32, y + 5, "T = " + r["t"], 17, ink, True)
    for n, (k, c) in enumerate(
        [("stock_us", gray), ("prior_us", gold), ("candidate_us", green)]
    ):
        w = float(r[k]) * 160
        rect(144, y - 16 + 11 * n, w, 9, c)
    text(973, y + 6, f"{float(r['cb']):.3f}×", 19, green, True, "end")
line(30, 416, 1008, 416)
text(
    30,
    443,
    "Bars show median times over five process sets. Ratios use within-set pairs before taking the median.",
    16,
    slate,
)
finish("graph", 464)

parts = []
text(30, 39, "Two H100s  /  complete generation and streaming", 25, bold=True)
text(
    30,
    72,
    "Wall time saved vs stock  ·  TP2 + expert parallelism  ·  five independent pairs per row",
    18,
    slate,
)
scale = lambda x: 606 + 131 * x
for i in range(-2, 3):
    x = scale(i)
    line(x, 118, x, 350, slate if i == 0 else "#dce5ea", 2 if i == 0 else 1)
    text(x, 108, str(i) + "%", 16, slate, False, "middle")
text(985, 108, "Median", 16, slate, True, "end")
for j, (label, ref) in enumerate(
    [
        ("Qwen3  /  Graph", "qwen"),
        ("Qwen3 Coder  /  Graph", "coder"),
        ("Qwen3  /  Eager", "eager"),
        ("HTTP  /  single", "single"),
        ("HTTP  /  fixed arrivals", "fixed"),
    ]
):
    y = 140 + j * 47 + (16 if j > 2 else 0)
    if j == 3:
        line(30, y - 33, 1006, y - 33)
    v = (
        stats["models"][ref]["request"]["wall"]
        if ref in stats["models"]
        else stats["http"][ref]["latency"]
    )
    points = [100 * (1 - 1 / x) for x in v["pairs"]]
    val = 100 * (1 - 1 / v["gm"])
    color = red if val < 0 else green
    text(30, y + 6, label, 18, ink, True)
    line(scale(min(points)), y, scale(max(points)), y, color, 3)
    for pt in points:
        circle(scale(pt), y, 4, color)
    circle(scale(val), y, 9, "white")
    circle(scale(val), y, 7, color)
    text(990, y + 6, f"{val:+.2f}%", 18, color, True, "end")
line(30, 372, 1008, 372)
text(
    30,
    398,
    "Lines show the full observed range. Larger dots mark medians. Negative values mean slower requests.",
    16,
    slate,
)
b = stats["http"]["burst"]["latency"]
text(
    30,
    425,
    f"Burst traffic is off this scale ({100 * (1 - 1 / b['lo']):+.1f}% to {100 * (1 - 1 / b['hi']):+.1f}%). See the HTTP table for all three regimes.",
    16,
    slate,
)
finish("requests", 446)

parts = []
text(30, 38, "Top-K kernel time in model traces", 25, bold=True)
text(
    30,
    69,
    "Sum over both ranks and six profiling windows per engine variant  ·  milliseconds",
    18,
    slate,
)
for j, (label, key) in enumerate(
    [
        ("Qwen3  /  Graph", "qwen"),
        ("Qwen3 Coder  /  Graph", "coder"),
        ("Qwen3  /  Eager", "eager"),
    ]
):
    y = 124 + 72 * j
    text(30, y + 4, label, 18, ink, True)
    for i, (arm, c) in enumerate([("stock", gray), ("patched", green)]):
        us = stats["models"][key]["gates"][arm]["gate_us"] / 1000
        rect(300, y + i * 24 - 22, us * 56, 18, c)
        text(311 + us * 56, y + i * 24 - 7, f"{us:.2f} ms", 15, c, True)
for j, (name, c) in enumerate([("Upstream", gray), ("This change", green)]):
    rect(33 + 185 * j, 318, 18, 16, c)
    text(60 + 185 * j, 333, name, 17, c, True)
text(
    30,
    371,
    "2,112 of 2,304 calls selected the new path in each patched run. Overlapping rank times do not measure latency.",
    16,
    slate,
)
finish("profile", 391)
