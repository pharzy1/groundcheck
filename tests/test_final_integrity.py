"""Quote-integrity classifier on real excerpts (record 53) and mutations of them.
Test code, not accuracy; never used in any metric."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from final import classify_quote  # noqa: E402

from groundcheck.types import Source  # noqa: E402


def test_classify_quote(ex):
    a = Source("article", ex["jutting_source"])
    b = Source("other", ex["getty_source"])
    srcs = [a, b]
    assert classify_quote({"doc_id": "article", "text": ex["jutting_source"]}, srcs)[0] == "ok"
    assert classify_quote({"doc_id": "other", "text": ex["jutting_source"]}, srcs) == ("wrong_doc", "article")
    num = ex["jutting_source"].replace("29-year-old", "31-year-old")            # mutation: altered number
    assert classify_quote({"doc_id": "article", "text": num}, srcs)[0] == "near_miss_numbers"
    word = ex["jutting_source"].replace("charged", "accused")                  # mutation: altered word
    assert classify_quote({"doc_id": "article", "text": word}, srcs)[0] == "near_miss_words"
    made_up = "The court released the banker on bail pending a psychiatric review next month."   # mutation
    assert classify_quote({"doc_id": "article", "text": made_up}, srcs)[0] == "not_in_source"
