"""pytest plugin and assert_grounded, on a recorded real case: the Old Faithful demo (NPS page,
real Claude Haiku 5.5 answer) replayed from demo/old-faithful/cache at $0 (cache-only, no API)."""
from pathlib import Path

import pytest

from groundcheck import llm as llm_mod
from groundcheck.llm import CacheMiss
from groundcheck.testing import GroundingError, assert_grounded

DEMO = Path(__file__).resolve().parents[1] / "demo/old-faithful"
ANSWER = (DEMO / "answer.txt").read_text()
SOURCES = DEMO / "source"
CACHE = DEMO / "cache"


@pytest.fixture(autouse=True)
def _usage_log(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "USAGE_LOG", tmp_path / "usage.jsonl")   # don't touch the project log


def test_assert_grounded_passes_at_its_rate():
    rep = assert_grounded(ANSWER, SOURCES, min_rate=0.75, max_cost=0, cache_dir=CACHE)
    assert rep["usage"]["calls"] == 0 and rep["usage"]["cached_calls"] > 0
    assert rep["counts"]["supported"] == 12


def test_assert_grounded_fails_with_claims_and_report(tmp_path):
    html = tmp_path / "r.html"
    with pytest.raises(GroundingError) as e:
        assert_grounded(ANSWER, SOURCES, min_rate=0.9, max_cost=0, cache_dir=CACHE, html=html)
    msg = str(e.value)
    assert msg.startswith("grounded rate 0.75 < 0.90: 4 of 16 checkable claims not supported")
    assert "[contradicted] The page gives no details about Castle, Grand, Daisy, and Riverside geysers." in msg
    assert str(html) in msg and html.exists()


def test_cache_miss_never_calls_the_api():
    with pytest.raises(CacheMiss):
        assert_grounded("Old Faithful erupts every hour.", SOURCES, max_cost=0, cache_dir=CACHE)   # not recorded


def test_max_cost_required_in_ci(monkeypatch):
    monkeypatch.setenv("CI", "true")
    with pytest.raises(ValueError, match="max_cost is required in CI"):
        assert_grounded(ANSWER, SOURCES, cache_dir=CACHE)


PLUGIN_TEST = f'''
ANSWER = open({str(DEMO / "answer.txt")!r}).read()
SOURCES = {str(SOURCES)!r}

def test_ok(groundcheck):
    groundcheck.assert_grounded(ANSWER, SOURCES, min_rate=0.7)

def test_strict(groundcheck):
    groundcheck.assert_grounded(ANSWER, SOURCES, min_rate=0.9)
'''


def test_plugin_fixture(pytester, tmp_path):
    pytester.makepyfile(test_demo=PLUGIN_TEST)
    res = pytester.runpytest("--groundcheck-max-cost", "0", "--groundcheck-cache-dir", str(CACHE),
                             "--groundcheck-report-dir", str(tmp_path / "reports"))
    res.assert_outcomes(passed=1, failed=1)
    res.stdout.fnmatch_lines(["*grounded rate 0.75 < 0.90*", "*[[]unsupported[]] The page doesn't say how Old Faithful got its name.*",
                              "*HTML report: *test_demo.py_test_strict-1.html*"])


def test_plugin_requires_max_cost_in_ci(pytester, monkeypatch):
    monkeypatch.setenv("CI", "true")
    pytester.makepyfile(test_demo=PLUGIN_TEST)
    res = pytester.runpytest("--groundcheck-cache-dir", str(CACHE))
    res.assert_outcomes(failed=2)
    res.stdout.fnmatch_lines(["*set --groundcheck-max-cost*"])


def test_plugin_ini_options(pytester):
    pytester.makeini(f"[pytest]\ngroundcheck_max_cost = 0\ngroundcheck_cache_dir = {CACHE}\n")
    pytester.makepyfile(test_demo=PLUGIN_TEST)
    pytester.runpytest().assert_outcomes(passed=1, failed=1)
