"""Deterministic verification of a judge's proposed verdict. No LLM calls.

The judge proposes a verdict plus quotes. Its verdict counts only if the quotes hold up:

  Check 1 (every verdict that cites evidence): each quote is found verbatim in the named source
          after normalization (see normalize.py), and has at least MIN_QUOTE_WORDS words.
  Check 2 (supported): every number, percent, currency amount, date and proper noun in the claim
          appears, in an equivalent form, in the union of the located quotes (see entities.py).
  Check 2 (contradicted): every proper noun in the claim appears in the located quotes. Numbers,
          dates and amounts are not required, since a contradicting passage usually states a
          different one.

  supported      -> needs check 1 and the supported form of check 2
  contradicted   -> needs check 1 and the contradicted form of check 2
  not_checkable  -> allowed only when the claim was marked checkable=False upstream (opinion, advice,
                    meta-statement); otherwise the claim is checkable and becomes unsupported
  unsupported    -> stays unsupported (no evidence needed)

Any failure makes the final verdict "unsupported", with the reasons recorded. Nothing can become
"supported" without passing both checks.
"""
from __future__ import annotations

import re

from .entities import Entity, extract, matches
from .normalize import Normalized, normalize
from .types import VERDICTS, Evidence, Failure, Quote, Source, VerifyResult

MIN_QUOTE_WORDS = 3


def locate(quote: str, source: Source | Normalized | str) -> Evidence | None:
    """Find `quote` verbatim (after normalization) in the source. Returns original offsets (first match)
    and the number of matches. Given an already-normalized source, `text` and `doc_id` are left empty."""
    doc = source if isinstance(source, Normalized) else normalize(source.text if isinstance(source, Source) else source)
    q = normalize(quote).text
    if not q:
        return None
    i = doc.text.find(q)
    if i < 0:
        return None
    n, j = 0, i
    while j >= 0:
        n += 1
        j = doc.text.find(q, j + 1)
    a, b = doc.span(i, i + len(q))
    original = source.text if isinstance(source, Source) else source if isinstance(source, str) else ""
    return Evidence(doc_id=source.id if isinstance(source, Source) else "", start=a, end=b,
                    text=original[a:b], occurrences=n)


def check_entities(claim: str, evidence_text: str, kinds: set[str] | None = None) -> list[dict]:
    """For each entity in the claim (optionally only some kinds): is it in the evidence text?"""
    span_entities = extract(evidence_text)
    span_norm = normalize(evidence_text).text
    out = []
    for e in extract(claim):
        if kinds is not None and e.kind not in kinds:
            continue
        out.append({"kind": e.kind, "text": e.text, "found": matches(e, span_entities, span_norm)})
    return out


def verify(claim: str, proposed_verdict: str, quotes: list[Quote], sources: dict[str, Source],
           checkable: bool = True, _normalized: dict[str, Normalized] | None = None) -> VerifyResult:
    res = VerifyResult(verdict="unsupported", proposed_verdict=proposed_verdict)
    if proposed_verdict not in VERDICTS:
        res.failures.append(Failure("invalid_verdict", f"judge returned {proposed_verdict!r}"))
        return res
    if proposed_verdict == "unsupported":
        return res
    if proposed_verdict == "not_checkable":
        if checkable:
            res.failures.append(Failure("not_checkable_not_allowed",
                                        "the claim was marked checkable upstream, so the judge may not skip it"))
        else:
            res.verdict = "not_checkable"
        return res

    # supported / contradicted: check 1
    if not quotes:
        res.failures.append(Failure("no_quotes", f"verdict {proposed_verdict} given without any quoted evidence"))
        return res
    cache = _normalized if _normalized is not None else {}
    for q in quotes:
        src = sources.get(q.doc_id)
        if src is None:
            res.failures.append(Failure("unknown_doc", f"quote cites unknown document {q.doc_id!r}"))
            continue
        if len(re.findall(r"\w+", q.text)) < MIN_QUOTE_WORDS:
            res.failures.append(Failure("quote_too_short", f"quote {q.text!r} has fewer than {MIN_QUOTE_WORDS} words"))
            continue
        if q.doc_id not in cache:
            cache[q.doc_id] = normalize(src.text)
        ev = locate(q.text, cache[q.doc_id])
        if ev is None:
            res.failures.append(Failure("quote_not_found", f"quote not found in {q.doc_id}: {q.text!r}"))
            continue
        ev.doc_id = q.doc_id
        ev.text = src.text[ev.start:ev.end]
        res.evidence.append(ev)
    if res.failures:
        return res

    # check 2
    joined = " … ".join(e.text for e in res.evidence)
    kinds = None if proposed_verdict == "supported" else {"proper"}
    res.checked_entities = check_entities(claim, joined, kinds)
    for ce in res.checked_entities:
        if not ce["found"]:
            res.failures.append(Failure("entity_missing",
                                        f"{ce['kind']} {ce['text']!r} from the claim is not in the quoted evidence"))
    if not res.failures:
        res.verdict = proposed_verdict
    return res
