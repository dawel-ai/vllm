"""Use the real range iterator on a disjoint residual transform.
The compiler callback counts requests. It does not stand in for backend build time.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.compilation import piecewise_backend as pw
from vllm.config.compilation import CompilationConfig, CompilationMode


def trip(ends, engine_cfg=None):
    cfg = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE, compile_ranges_endpoints=ends
    )
    if engine_cfg is not None:
        import copy

        cfg = copy.copy(engine_cfg)
        cfg.compile_ranges_endpoints = list(ends)
    ranges = cfg.get_compile_ranges()
    events = []
    runs = []
    graph = torch.fx.symbolic_trace(lambda x: torch.relu(x + 1))
    x = torch.arange(64, device="cuda", dtype=torch.float32)[:, None]
    for node in graph.graph.nodes:
        if node.op == "placeholder":
            node.meta["example_value"] = x

    def compile_block(g, args, extra, config, compile_range, **kw):
        events.append((compile_range.start, compile_range.end))

        def f(x):
            runs.append(x.shape[0])
            return g(x)

        return f

    obj = SimpleNamespace(
        graph=graph,
        compilation_config=cfg,
        _log_compile_start=lambda _: None,
        range_entries={r: pw.RangeEntry(compile_range=r) for r in ranges},
        vllm_backend=SimpleNamespace(
            compiler_manager=SimpleNamespace(compile=compile_block),
            inductor_config={},
            is_encoder=False,
        ),
        piecewise_compile_index=1,
        total_piecewise_compiles=3,
    )
    pw.PiecewiseBackend.compile_all_ranges(obj)
    pw.PiecewiseBackend.compile_all_ranges(obj)
    assert len(events) == len(ranges)
    for m in [1, 2, 3, 4, 5, 16, 64]:
        key = cfg.find_compile_range(m, ranges)
        got = obj.range_entries[key].runnable(x[:m])
        assert torch.equal(got, torch.relu(x[:m] + 1))
    assert runs == [1, 2, 3, 4, 5, 16, 64]
    return {
        "endpoints": ends,
        "requests": events,
        "invocations": runs,
        "cache_key_uses_endpoints": "compile_ranges_endpoints"
        in str(cfg.compile_factors()),
    }


def test_unrelated28():
    # The bare CompilationConfig has unresolved RuntimeDefault fields. Hydrate
    # them through the same parent that production uses before computing factors.
    from vllm.config import VllmConfig

    resolved = VllmConfig(
        compilation_config=CompilationConfig(mode=CompilationMode.VLLM_COMPILE)
    ).compilation_config
    result = [trip(e, resolved) for e in ([8192], [4, 8192], [4, 16, 8192])]
    Path("out/unrelated.json").write_text(json.dumps(result))
    assert [len(r["requests"]) for r in result] == [1, 2, 3]
