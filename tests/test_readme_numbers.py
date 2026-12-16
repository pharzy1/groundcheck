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
