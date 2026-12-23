"""Summarize fresh runs from reproduce.sh after recording all pairs on the same host."""

import json, sys
from pathlib import Path
from compare import previous
from model_metrics import model, service
from routing import analyze

for arg in sys.argv[1:]:
    p = Path(arg)
    rows = [
        dict(file=f.stem, **json.loads(line))
        for f in sorted(p.glob("*.jsonl"))
        for line in f.open()
    ]
    if p.name == "compare":
        assert len(rows) == 125
        z = previous(rows)
    elif p.name in ("full", "rotation"):
        assert len(rows) == (230 if p.name == "full" else 78)
        z = analyze(rows, p.name == "rotation")
    elif p.name == "service":
        z = service(rows)
    elif p.name in ("qwen", "coder", "eager"):
        z = model(rows, "patched", p.name == "eager")
    else:
        raise SystemExit(f"Unknown stage {p}")
    print(json.dumps({p.name: z}, allow_nan=False))
