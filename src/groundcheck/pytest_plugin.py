"""pytest plugin (registered as `groundcheck` via the pytest11 entry point).

Fixture `groundcheck`: `groundcheck.assert_grounded(answer, sources, min_rate=0.9)` with defaults
from the command line or ini file:
  --groundcheck-max-cost / groundcheck_max_cost      (required in CI; 0 = committed cache only)
  --groundcheck-cache-dir / groundcheck_cache_dir
  --groundcheck-report-dir / groundcheck_report_dir  (HTML report per call; path shown on failure)
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest


def pytest_addoption(parser):
    g = parser.getgroup("groundcheck")
    for name, help_ in (("max-cost", "max $ per assert_grounded call (required in CI; 0 = cache only)"),
                        ("cache-dir", "groundcheck cache directory (commit it to replay at $0)"),
                        ("report-dir", "write an HTML report per call here")):
        g.addoption(f"--groundcheck-{name}", default=None, help=help_)
        parser.addini(f"groundcheck_{name.replace('-', '_')}", help_, default=None)


def _opt(config, name):
    return config.getoption(f"--groundcheck-{name}") or config.getini(f"groundcheck_{name.replace('-', '_')}")


class _Checker:
    def __init__(self, request):
        self._request, self._n = request, 0
        cfg = request.config
        mc = _opt(cfg, "max-cost")
        self.max_cost = None if mc in (None, "") else float(mc)
        self.cache_dir = _opt(cfg, "cache-dir") or None
        self.report_dir = _opt(cfg, "report-dir") or None

    def assert_grounded(self, answer, sources, min_rate: float = 1.0, **kw):
        __tracebackhide__ = True
        from .testing import assert_grounded, in_ci
        if self.max_cost is None and "max_cost" not in kw and in_ci():
            pytest.fail("groundcheck: set --groundcheck-max-cost (or groundcheck_max_cost in the ini file) in CI; "
                        "0 replays a committed cache at $0", pytrace=False)
        kw.setdefault("max_cost", self.max_cost)
        kw.setdefault("cache_dir", self.cache_dir)
        if self.report_dir and "html" not in kw:
            self._n += 1
            name = re.sub(r"[^\w.-]+", "_", self._request.node.nodeid)
            kw["html"] = Path(self.report_dir) / f"{name}-{self._n}.html"
        return assert_grounded(answer, sources, min_rate, **kw)


@pytest.fixture
def groundcheck(request):
    """Call `groundcheck.assert_grounded(answer, sources, min_rate=...)` in a test."""
    return _Checker(request)
