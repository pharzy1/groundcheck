"""The README's "What it gives you" numbers must match the committed test results
(results/test/test-results.json). Reads files only."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "results/test/test-results.json").read_text())
README = (ROOT / "README.md").read_text()
SUMMARY = README.split("## What it gives you", 1)[1].split("\n## ", 1)[0]


def test_displayed_quotes():
    d = RESULTS["integrity"]["(final) displayed quotes (verified)"]
    missing = sum(d[k]["count"] for k in ("not_in_source", "near_miss", "wrong_doc"))
    assert f"{missing} of the {d['quotes']:,}" in " ".join(SUMMARY.split())


def test_responses():
    assert f"On {RESULTS['responses']} held-out RAGTruth responses" in " ".join(SUMMARY.split())


def test_matched_differences():
    m = RESULTS["matched"]["(final) vs (a)"]
    diffs = [x["diff"] for x in m]
    assert all(x["diff_ci95"][0] <= 0 <= x["diff_ci95"][1] for x in m)
    lo, hi = min(diffs), max(diffs)
    text = " ".join(SUMMARY.split())
    assert re.search(rf"−{abs(100 * lo):.1f} to \+{100 * hi:.1f} points", text), (lo, hi)
    assert "every 95% interval includes zero" in text


FOUND = README.split("## What we found", 1)[1].split("\n## ", 1)[0]


def _pct(r, num, den):
    return f"{100 * r[num] / r[den]:.1f}%"


def test_rule_based_bullet():
    a5 = RESULTS["results"]["(a) plain baseline"]["confidence = 5"]
    c1 = RESULTS["results"]["(c) old strict pipeline"]["any confidence"]
    text = " ".join(FOUND.split())
    assert f"refused {round(100 * c1['false_alarms'] / c1['gold_supported_claims'])}% of correct claims on test" in text
    assert (f"({_pct(a5, 'false_alarms', 'gold_supported_claims')} false alarms, "
            f"{_pct(a5, 'false_supported', 'gold_unsupported_claims')} false-supported)") in text
    assert (f"({_pct(c1, 'false_alarms', 'gold_supported_claims')}, "
            f"{_pct(c1, 'false_supported', 'gold_unsupported_claims')})") in text
    assert a5["false_alarms"] / a5["gold_supported_claims"] < c1["false_alarms"] / c1["gold_supported_claims"]


def test_dev_rule_table_backs_bullet():
    d = json.loads((ROOT / "results/dev/final-decision.json").read_text())
    named = ("number/date/percent/currency mismatch", "name_missing", "anchor_too_far", "anchor_not_found",
             "pronoun backstop")
    for key in ("rules_on_top_of_b", "rules_on_top_of_quoting_baseline"):
        rows = {r["rule"]: r for r in d[key]["table"]}
        assert not any(rows[n]["worth_it"] for n in named), key
