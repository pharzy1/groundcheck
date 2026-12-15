"""Pipeline plumbing without API calls: cost arithmetic, the cost guard, chunk offsets.
No model output is faked here; recorded real responses arrive with the Milestone 2 run."""
import pytest

from groundcheck import llm as L
from groundcheck.retrieve import Retriever, chunk
from groundcheck.types import Source


def test_price_tiers_match_pricing_page_2026_12_15():
    assert L.price("claude-haiku-5-5", 100_000, 0) == pytest.approx(100_000 * 0.10 / 1e6)
    assert L.price("claude-haiku-5-5", 1000, 1_000_000) == pytest.approx((1000 * 0.10 + 1_000_000 * 0.50) / 1e6)
    assert L.price("claude-haiku-5-5", 100_001, 0) == pytest.approx(100_001 * 0.50 / 1e6)
    with pytest.raises(ValueError):
        L.price("unknown-model", 1, 1)


class _NoCallClient:
    class messages:
        @staticmethod
        def count_tokens(**kw):
            class R: input_tokens = 2_000_000
            return R()

        @staticmethod
        def create(**kw):
            raise AssertionError("must not be called when over the limit")


def test_cost_guard_refuses_before_calling(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "CACHE_DIR", tmp_path / "c")
    monkeypatch.setattr(L, "USAGE_LOG", tmp_path / "u.jsonl")
    llm = L.LLM(client=_NoCallClient(), meter=L.Meter(max_cost=0.05))
    with pytest.raises(L.CostLimitExceeded, match="run limit"):
        llm.json(purpose="t", version="t", system="s", user="u", schema={"type": "object"}, max_tokens=10)


def test_project_cap_reads_usage_log(tmp_path, monkeypatch):
    log = tmp_path / "u.jsonl"
    log.write_text('{"cost_usd": 14.99}\n')
    monkeypatch.setattr(L, "USAGE_LOG", log)
    monkeypatch.setattr(L, "CACHE_DIR", tmp_path / "c")
    llm = L.LLM(client=_NoCallClient(), meter=L.Meter(max_cost=100))
    with pytest.raises(L.CostLimitExceeded, match="project cap"):
        llm.json(purpose="t", version="t", system="s", user="u", schema={"type": "object"}, max_tokens=10)


def test_chunks_cover_source_with_exact_offsets(ex):
    s = Source("d", " ".join([ex["drinking_source"]] * 6))
    ps = chunk(s, size=30, overlap=10)
    assert ps[0].start == 0 and ps[-1].end == len(s.text)
    assert all(s.text[p.start:p.end] == p.text for p in ps)
    r = Retriever([s, Source("g", ex["getty_source"])])
    assert r.top("Gordon Getty net worth", 1)[0].doc_id == "g"
