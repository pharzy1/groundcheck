"""Whole-split checks on RAGTruth train (QA + Summary). Skipped unless `make data` has run.

1. The extractor runs on every response and source, and leaves no decimal digit unchecked.
2. Every response sentence (5+ words) that appears verbatim in its source is accepted as supported
   when quoted in full: normalization and entity parsing must not cause false rejections.
"""
import json
import re
from pathlib import Path

import pytest

from groundcheck.entities import extract
from groundcheck.normalize import norm
from groundcheck.types import Quote, Source
from groundcheck.verify import verify

DATA = Path(__file__).resolve().parents[1] / "data/ragtruth"
pytestmark = pytest.mark.skipif(not (DATA / "response.jsonl").exists(), reason="run `make data` first")


@pytest.fixture(scope="module")
def train():
    resp = [json.loads(l) for l in open(DATA / "response.jsonl")]
    src = {s["source_id"]: s for s in map(json.loads, open(DATA / "source_info.jsonl"))}
    out = []
    for r in resp:
        s = src[r["source_id"]]
        if r["split"] == "train" and s["task_type"] in ("QA", "Summary"):
            si = s["source_info"]
            out.append((r, si if isinstance(si, str) else json.dumps(si)))
    return out


def test_no_unchecked_digits(train):
    texts = [r["response"] for r, _ in train] + list({s for _, s in train})
    bad = []
    for t in texts:
        digits = "".join(c for c in t if c.isdecimal())
        covered = "".join(c for e in extract(t) for c in e.text if c.isdecimal())
        if digits != covered:
            bad.append(t[:80])
    assert not bad, bad[:5]


def test_verbatim_sentences_are_accepted(train):
    total, rejected = 0, []
    for r, s in train:
        ns = norm(s)
        for sent in re.split(r"(?<=[.!?])\s+", r["response"]):
            if len(sent.split()) < 5 or norm(sent) not in ns:
                continue
            total += 1
            v = verify(sent, "supported", [Quote("d", sent)], {"d": Source("d", s)})
            if v.verdict != "supported":
                rejected.append((r["id"], sent, [f.message for f in v.failures]))
    assert total > 2000
    assert not rejected, rejected[:5]
