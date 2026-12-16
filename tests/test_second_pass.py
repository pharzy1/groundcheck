"""Second-pass selection (eval/second_pass.py) on the recorded Old Faithful demo report. No API calls."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import second_pass as SP  # noqa: E402

CLAIMS = json.loads((ROOT / "demo/old-faithful/report.json").read_text())["claims"]


def test_content_words_drop_function_words_keep_numbers():
    assert SP.content_words("Old Faithful erupts about every 102 minutes (± 10 minutes).") == \
        {"old", "faithful", "erupts", "every", "102", "minutes", "10"}


def test_coverage():
    assert SP.coverage("Old Faithful averages 130 feet in height.", ["average 130 feet"]) == 2 / 6
    assert SP.coverage("Old Faithful averages 130 feet.", ["Old Faithful averages 130 feet"]) == 1.0
    assert SP.coverage("the and of", []) == 1.0     # no content words: nothing to cover


def test_only_supported_claims_and_cap():
    picked = SP.select(CLAIMS)
    assert all(CLAIMS[i]["verdict"] == "supported" for i, _ in picked)
    assert len(picked) <= -(-len(CLAIMS) * 25 // 100)


def test_priority_low_confidence_first():
    claims = json.loads(json.dumps(CLAIMS))
    claims[5]["judge_confidence"] = 2          # make one supported claim low-confidence
    picked = SP.select(claims)
    assert picked[0] == (5, "confidence") or picked[0] == (5, "both")
