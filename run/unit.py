# SPDX-License-Identifier: Apache-2.0
"""Upstream test file, no extraction, with provenance checks for both wheels."""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
import torch
import vllm
from vllm import _custom_ops


def main():
    dst, arm = Path(sys.argv[1]), sys.argv[2]
    root = Path(os.environ["EXPECT_ROOT"]).resolve()
    assert Path(vllm.__file__).resolve().parent == root / "vllm"
    (lib,) = (root / "vllm").glob("_moe_C*.so")
    assert str(lib) in Path("/proc/self/maps").read_text()
    passed = []

    class Report:
        @pytest.hookimpl
        def pytest_runtest_logreport(self, report):
            if report.when == "call" or report.failed or report.skipped:
                passed.append([report.nodeid, report.outcome])

    code = pytest.main(
        [
            "--import-mode=importlib",
            "-q",
            "tests/kernels/moe/test_moe.py",
            "-k",
            "moe_sum",
            "--disable-warnings",
        ],
        plugins=[Report()],
    )
    (dst / f"tests-{arm}.json").write_text(
        json.dumps(
            dict(
                code=int(code),
                cases=passed,
                version=vllm.__version__,
                sha=hashlib.sha256(lib.read_bytes()).hexdigest(),
            )
        )
    )
    assert (
        code == 0 and len(passed) >= 190 and all(row[1] == "passed" for row in passed)
    )
    assert Path(vllm.__file__).resolve().is_relative_to(root)


if __name__ == "__main__":
    os.chdir(Path(os.environ["SOURCE_TREE"]))
    main()
