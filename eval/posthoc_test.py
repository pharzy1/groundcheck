"""ANALYSIS AFTER THE TEST RUN (descriptive only; not in TEST_PLAN.md; nothing re-scored).

Splits the test run's not-found judge quotes (final arm, judge-q1, before verification) into the
classes used on dev, by deterministic rules applied in this order:

  ellipsis_splice       the quote contains ... or an ellipsis character, and every piece between
                        them is in the cited document (letters/digits only, case-folded)
  punctuation_whitespace  with only letters and digits kept (case-folded), the quote is inside the
                        document: quotation marks, brackets, dashes or spacing differ.
                        `cut_mid_word` marks quotes that start or end inside a source word.
  truncated_at_boundary the source text is broken at a passage/sentence/list boundary and the quote
                        repairs it, content unchanged: every difference from the closest source
                        window is a word whose first letters the source lost where two pieces were
                        joined ("removal.irst" for "First", "2he" for "The"), or a bare list number
                        the source has inside a sentence ("fight 1  fleas"); or the start of the quote
                        (>= half its words) matches text that ends at the end of a document or line
  names_or_numbers      closest source window (token similarity >= 0.8) differs in a token that
                        has a digit or a capital letter
  words_changed         closest window differs only in lowercase words
  not_in_source         no window reaches 0.8

Writes results/test/posthoc-altered-quotes.json (counts and record ids only; no source text) and
results/full/posthoc-altered-quotes-examples.json (with text; gitignored).
"""
import difflib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final import classify_quote  # noqa: E402
from ragtruth import record  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_A = re.compile(r"[^0-9a-z]+")
_TOK = re.compile(r"[\w$%.,'-]+")
ELLIPSIS = re.compile(r"\.\.\.|…")
SEED = 20261220
ORDER = ["punctuation_whitespace", "ellipsis_splice", "truncated_at_boundary", "names_or_numbers", "words_changed", "not_in_source"]
CONTENT = {"names_or_numbers", "words_changed"}


def alnum(s):
    return _A.sub("", s.casefold())


def words(s):
    return re.findall(r"\w+", s)


def closest(q, text, slack=2):
    """Best-matching source window of the quote's length +/- `slack` words (token similarity)."""
    qt, dt = words(q), words(text)
    qf, df = [x.casefold() for x in qt], [x.casefold() for x in dt]
    best, where = 0.0, None
    for n in range(max(1, len(qt) - slack), len(qt) + slack + 1):
        for k in range(max(1, len(dt) - n + 1)):
            r = difflib.SequenceMatcher(None, qf, df[k:k + n], autojunk=False).ratio()
            if r > best:
                best, where = r, dt[k:k + n]
    return best, where


def _lost_prefix(qtok, stok):
    q, s = qtok.casefold(), re.sub(r"^\d+", "", stok.casefold())
    return len(s) >= 1 and len(q) > len(s) and q.endswith(s) and len(q) - len(s) <= 2


def boundary_only(ops, qw, w):
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        if tag == "delete" or (tag == "insert" and not all(x.isdigit() for x in w[j1:j2])):
            return False
        if tag == "replace" and not (i2 - i1 == j2 - j1 and all(_lost_prefix(a, b) for a, b in zip(qw[i1:i2], w[j1:j2]))):
            return False
    return True


def classify(q, doc):
    text = doc.text
    if ELLIPSIS.search(q):
        parts = [alnum(p) for p in ELLIPSIS.split(q) if alnum(p)]
        if parts and all(p in alnum(text) for p in parts):
            return "ellipsis_splice", {}
    a = alnum(q)
    if a and a in alnum(text):
        qw = words(q)
        cut = bool(qw) and not (re.search(r"(?<!\w)" + re.escape(qw[0]), text, re.I) and re.search(re.escape(qw[-1]) + r"(?!\w)", text, re.I))
        return "punctuation_whitespace", {"cut_mid_word": cut}
    qw = words(q)
    for k in range(len(qw) - 1, max(0, len(qw) // 2) - 1, -1):
        prefix = alnum(" ".join(qw[:k]))
        for seg in re.split(r"\n+", text):
            if prefix and alnum(seg).endswith(prefix):
                return "truncated_at_boundary", {"matched_words": k, "quote_words": len(qw)}
    r, w = closest(q, text)
    if r < 0.8:
        return "not_in_source", {"similarity": round(r, 3)}
    sm = difflib.SequenceMatcher(None, [x.casefold() for x in qw], [x.casefold() for x in w], autojunk=False)
    changed = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            changed += qw[i1:i2] + w[j1:j2]
    r0, w0 = closest(q, text, slack=0)
    sm0 = difflib.SequenceMatcher(None, [x.casefold() for x in qw], [x.casefold() for x in w0 or []], autojunk=False)
    if boundary_only(sm.get_opcodes(), qw, w) or (w0 and boundary_only(sm0.get_opcodes(), qw, w0)):
        return "truncated_at_boundary", {"similarity": round(r, 3), "changed_tokens": changed}
    kind = "names_or_numbers" if any(re.search(r"\d|[A-Z]", t) for t in changed) else "words_changed"
    return kind, {"similarity": round(r, 3), "changed_tokens": changed, "closest_source_words": " ".join(w)}


def main():
    rows = json.loads((ROOT / "results/full/test-results-rows.json").read_text())["final"]
    total, items = 0, []
    for r in rows:
        srcs = record(r["id"])["sources"]
        by_id = {s.id: s for s in srcs}
        for ci, c in enumerate(r["report"]["claims"]):
            for qi, q in enumerate(c["judge_quotes"]):
                total += 1
                k, _ = classify_quote(q, srcs)
                if k in ("ok", "wrong_doc"):
                    continue
                doc = by_id.get(q["doc_id"]) or srcs[0]
                cls, info = classify(q["text"], doc)
                items.append({"record": r["id"], "claim_index": ci, "quote_index": qi, "class": cls,
                              "integrity_kind": k, **info, "_quote": q["text"], "_claim": c["claim"], "_verdict": c["verdict"]})
    counts = {k: sum(i["class"] == k for i in items) for k in ORDER}
    out = {
        "label": "analysis after the test run (descriptive only; not pre-registered; nothing re-scored)",
        "source": "results/test/test-results.json run; final arm judge-q1 quotes before verification",
        "quotes_total": total,
        "not_found_total": len(items),
        "classes": {k: {"count": v, "per_1000_quotes": round(1000 * v / total, 2)} for k, v in counts.items()},
        "cut_mid_word": sum(bool(i.get("cut_mid_word")) for i in items),
        "content_changing": {"count": sum(i["class"] in CONTENT for i in items),
                             "per_1000_quotes": round(1000 * sum(i["class"] in CONTENT for i in items) / total, 2)},
        "items": [{k: v for k, v in i.items() if not k.startswith("_") and k not in ("closest_source_words", "changed_tokens")} for i in items],
    }
    (ROOT / "results/test/posthoc-altered-quotes.json").write_text(json.dumps(out, indent=1) + "\n")
    content = [i for i in items if i["class"] in CONTENT]
    random.Random(SEED).shuffle(content)
    (ROOT / "results/full/posthoc-altered-quotes-examples.json").write_text(json.dumps({"all": items, "content_sample": content[:5]}, indent=1, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("quotes_total", "not_found_total", "classes", "cut_mid_word", "content_changing")}, indent=1))


if __name__ == "__main__":
    main()
