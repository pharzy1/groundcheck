"""LLM cache behaviour with a stub client (no API): identical concurrent requests make one call
and share its answer (the race that made two test-run claims inconsistent); cache-only mode."""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from groundcheck import llm as llm_mod
from groundcheck.llm import LLM, CacheMiss, Meter


class _Stub:
    def __init__(self):
        self.creates, self._n, self._lock = 0, 0, threading.Lock()
        self.messages = SimpleNamespace(count_tokens=lambda **kw: SimpleNamespace(input_tokens=100), create=self._create)

    def _create(self, **kw):
        with self._lock:
            self.creates += 1
            self._n += 1
            n = self._n
        time.sleep(0.05)   # long enough for every thread to arrive while the first call is in flight
        usage = SimpleNamespace(input_tokens=100, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return SimpleNamespace(usage=usage, stop_reason="end_turn",
                               content=[SimpleNamespace(type="text", text=json.dumps({"confidence": n}))])


@pytest.fixture
def llm(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "USAGE_LOG", tmp_path / "usage.jsonl")
    return LLM(meter=Meter(max_cost=1.0), client=_Stub(), cache_dir=tmp_path / "cache")


def _call(llm):
    return llm.json(purpose="judge", version="t", system="s", user="same claim", max_tokens=10,
                    schema={"type": "object"})["data"]["confidence"]


def test_identical_concurrent_requests_share_one_call(llm):
    with ThreadPoolExecutor(6) as ex:
        answers = list(ex.map(lambda _: _call(llm), range(6)))
    assert llm.client.creates == 1 and set(answers) == {1}


def test_cache_only_mode(tmp_path, llm):
    _call(llm)
    ro = LLM(meter=Meter(max_cost=0), client=_Stub(), cache_dir=tmp_path / "cache")
    assert _call(ro) == 1 and ro.client.creates == 0
    with pytest.raises(CacheMiss):
        ro.json(purpose="judge", version="t", system="s", user="new claim", max_tokens=10, schema={"type": "object"})
