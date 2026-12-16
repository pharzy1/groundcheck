"""The final configuration's one override, with recorded judge outputs (no API calls).
Strings marked "mutation" are edits for this file: test code, never used in any metric."""
from groundcheck.pipeline import Config, check
from groundcheck.types import Quote, Source
from groundcheck.verify import locate_quotes


class _Fake:
    """Recorded splitter output for split calls, scripted judge-q1 outputs for judge calls."""
    def __init__(self, claims, judgments):
        self.claims, self.judgments = claims, list(judgments)
        from groundcheck.llm import Meter
        self.meter, self.model = Meter(max_cost=0), "claude-haiku-5-5"

    def count_tokens(self, text):
        return len(text) // 4

    def json(self, purpose, **kw):
        if purpose in ("split", "resplit", "compound"):
            return {"data": {"claims": self.claims if purpose == "split" else []}}
        return {"data": self.judgments.pop(0)}


def test_locate_quotes_drops_and_logs(ex):
    srcs = {"a": Source("a", ex["jutting_source"]), "b": Source("b", ex["getty_source"])}
    ok, dropped = locate_quotes([Quote("a", "was charged with two counts of murder"),
                                 Quote("b", "was charged with two counts of murder"),           # wrong doc
                                 Quote("a", "was charged with three counts of murder"),         # mutation
                                 Quote("z", "anything at all here")], srcs)
    assert [e.text for e in ok] == ["was charged with two counts of murder"]
    assert [d["code"] for d in dropped] == ["quote_wrong_doc", "quote_not_found", "unknown_doc"]


def _run(ex, judgment, min_conf=1):
    answer = "Rurik Jutting, a 29-year-old Briton, was charged with two counts of murder."
    claims = [{"claim": answer, "checkable": True, "answer_spans": [answer]}]
    return check(answer, {"article": ex["jutting_source"]}, config=Config(min_confidence=min_conf),
                 llm=_Fake(claims, [judgment])).claims[0]


def test_supported_needs_a_verified_quote(ex):
    good = {"quotes": [{"doc_id": "article", "text": ex["jutting_source"]}], "verdict": "supported", "confidence": 5}
    c = _run(ex, good)
    assert c.verdict == "supported" and c.evidence and not c.dropped_quotes
    bad = {"quotes": [{"doc_id": "article", "text": ex["jutting_source"].replace("29", "31")}],    # mutation
           "verdict": "supported", "confidence": 5}
    c = _run(ex, bad)
    assert c.verdict == "unsupported" and c.evidence == [] and c.dropped_quotes[0]["code"] == "quote_not_found"
    assert c.failures[0]["code"] == "no_verified_quote"


def test_contradicted_also_needs_a_verified_quote(ex):
    c = _run(ex, {"quotes": [], "verdict": "contradicted", "confidence": 4})
    assert c.verdict == "unsupported"


def test_no_rule_checks_in_the_final_verdict(ex):
    # mutation: the claim adds a name the quote lacks; the old rules would refuse it, the final config does not
    answer = "Rurik Jutting, a banker from Kent, was charged with two counts of murder."
    claims = [{"claim": answer, "checkable": True, "answer_spans": [answer]}]
    j = {"quotes": [{"doc_id": "article", "text": ex["jutting_source"]}], "verdict": "supported", "confidence": 3}
    c = check(answer, {"article": ex["jutting_source"]}, llm=_Fake(claims, [j])).claims[0]
    assert c.verdict == "supported"


def test_min_confidence(ex):
    j = {"quotes": [{"doc_id": "article", "text": ex["jutting_source"]}], "verdict": "supported", "confidence": 4}
    assert _run(ex, dict(j), min_conf=4).verdict == "supported"
    c = _run(ex, dict(j), min_conf=5)
    assert c.verdict == "unsupported" and c.failures[0]["code"] == "below_min_confidence" and c.evidence
