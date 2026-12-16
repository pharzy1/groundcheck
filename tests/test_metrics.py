"""Metric code on hand-built rows (test code, not accuracy; never used in any metric)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import metrics as M  # noqa: E402


def claim(spans, verdict, judge_verdict=None, conf=None, failures=()):
    return {"spans": spans, "verdict": verdict, "judge_verdict": judge_verdict or verdict,
            "judge_confidence": conf, "failures": [{"code": f} for f in failures], "checkable": True}


ROWS = [{"gold": [{"start": 10, "end": 20}],
         "report": {"claims": [claim([(0, 15)], "unsupported", conf=4),                   # 5 of 15 chars on gold
                               claim([(30, 40)], "unverified", "supported", 5, ["name_missing"]),
                               claim([(50, 60)], "supported", conf=2)]}},
        {"gold": [],
         "report": {"claims": [claim([(0, 10)], "unsupported", "supported", 5, ["entity_missing"]),
                               claim([(20, 30)], "not_checkable")]}}]


def test_span_prf_is_char_overlap_pooled():
    s = M.span_prf(ROWS, "strict")      # pred: 0-15, 30-40 | 0-10 -> 35 chars; hit 5; gold 10
    assert (s["pred_chars"], s["gold_chars"]) == (35, 10)
    assert s["precision"] == round(5 / 35, 3) and s["recall"] == 0.5
    assert M.span_prf(ROWS, "lenient")["pred_chars"] == 25


def test_claim_metrics_and_reasons():
    m = M.claim_metrics(ROWS, "strict")
    assert (m["gold_unsupported_claims"], m["gold_supported_claims"]) == (1, 3)   # not_checkable left out
    assert m["false_supported"] == 0 and m["false_alarms"] == 2
    assert m["false_alarm_reasons"] == {"verifier soft (unverified)": 1, "verifier hard: numbers/dates": 1}
    assert M.claim_metrics(ROWS, "lenient")["false_alarms"] == 1


def test_support_score_and_curve():
    c = ROWS[0]["report"]["claims"]
    assert M.support_score(c[0], "b") == 2 and M.support_score(c[2], "b") == 7
    assert M.support_score(c[1], "c", "strict") == M.NEVER and M.support_score(c[1], "c", "lenient") == 10
    pts = M.curve_points([(7, False), (2, True), (M.NEVER, False)])
    t6 = [p for p in pts if p[0] == 6][0]
    assert t6[1:] == (0.5, 0.0)           # operating point t=6
    assert M.fs_at([(1, 0.0, 1.0), (2, 1.0, 0.0)], 0.25) == pytest.approx(0.75)
    assert M.fs_at([(1, 0.2, 1.0), (2, 1.0, 0.0)], 0.1) is None


def test_judge_v5_schema_has_confidence_last_and_paraphrase_rule():
    from groundcheck.judge import PROMPTS, _schema
    props = list(_schema("judge-v5")["properties"])
    assert props[-2:] == ["verdict", "confidence"]
    assert "taken a lot of flak" in PROMPTS["judge-v5"] and "Never list a difference in wording" in PROMPTS["judge-v5"]
    assert "confidence" not in _schema("judge-v4")["properties"]
