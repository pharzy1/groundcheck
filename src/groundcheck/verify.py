"""Deterministic verification of a judge's proposed verdict. No LLM calls.

The judge proposes a verdict plus quotes. Its verdict counts only if the quotes hold up:

  Check 1 (supported, contradicted): each quote is found verbatim in the source it names, after
          normalization (normalize.py), and has at least MIN_QUOTE_WORDS words. A quote that exists
          only in a different source fails with its own code (quote_wrong_doc).
  Minimum evidence (supported, contradicted): the located quotes together have at least
          MIN_EVIDENCE_WORDS words and share at least MIN_SHARED_CONTENT_WORDS content words with
          the claim (fewer if the claim itself has fewer). Content words: not stopwords, not part of
          one of the claim's entities (those are checked by check 2), case-insensitive, compared by
          a crude prefix stem (first 5 letters). This closes the "tiny quote"
          loophole, e.g. quoting just "in 1912" for a claim about 1912.
  Check 2 (supported): every number, percent, currency amount, date and proper noun in the claim
          appears, in an equivalent form, in the union of the located quotes (entities.py).
  Check 2 (contradicted): every proper noun in the claim appears in the located quotes. Numbers,
          dates and amounts are not required, since a contradicting passage usually states a
          different one.
  Reference backstop (supported): a claim with a third-person pronoun (he she it they his her its
          their him them) and no proper noun cannot be supported (unresolved_reference): nothing in
          it pins down who or what the evidence must be about. The claim splitter is supposed to
          resolve pronouns; this catches the ones it misses.

  supported      -> check 1, minimum evidence, supported check 2, reference backstop
  contradicted   -> check 1, minimum evidence, contradicted check 2
  not_checkable  -> allowed only when the claim was marked checkable=False upstream (opinion, advice,
                    meta-statement); otherwise the claim is checkable and becomes unsupported
  unsupported    -> stays unsupported (no evidence needed)

Any failure makes the final verdict "unsupported", with the reasons recorded. Nothing can become
"supported" without passing every check.

Known blind spot: negation and other meaning changes that keep the same words and entities ("rose"
vs "did not rise") pass these checks; only the judge can catch them.
"""
from __future__ import annotations

import re

from .entities import extract, matches
from .normalize import Normalized, normalize
from .types import VERDICTS, Evidence, Failure, Quote, Source, VerifyResult

MIN_QUOTE_WORDS = 3            # per quote
MIN_EVIDENCE_WORDS = 4         # all located quotes together
MIN_SHARED_CONTENT_WORDS = 1   # content words shared by claim and evidence (0 if the claim has none)
# Why 1, not 2: claims paraphrase their evidence ("The ship sank" vs "The Titanic sank"), and a crude
# word overlap is not a meaning check; the judge is. The rule's job is to stop quotes that carry the
# claim's entities and nothing else ("April 15, 1912") or are about something else, which 1 does
# (see tests/test_mutations.py). Its strictness cost is measured on dev in Milestone 4.

PRONOUN = re.compile(r"\b(?:he|she|it|they|his|her|its|their|him|them)\b", re.I)
STOPWORDS = set("""a an the and or but nor so yet for of in on at by to from with without within into onto
over under after before during since until while about above below between among through across
against along around as is are was were be been being am has have had having do does did doing
will would shall should can could may might must this that these those there here it its it's he
she they we you i his her their our your my me him them us who whom whose which what when where why
how if then than also both each every either neither some any all most more less few such other
another no not only just even still already again once very too not n't s t however moreover
furthermore additionally overall thus therefore meanwhile according""".split())


def _content_stems(text: str, entity_spans: list[tuple[int, int]]) -> set[str]:
    out = set()
    for m in re.finditer(r"[^\W\d_]+(?:'[^\W\d_]+)?", text):
        if any(a <= m.start() < b for a, b in entity_spans):
            continue
        w = normalize(m.group(0)).text
        w = re.sub(r"'s$", "", w)
        if w in STOPWORDS or len(w) < 3:
            continue
        out.add(w[:5])
    return out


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
            elsewhere = [d for d, s in sources.items() if d != q.doc_id
                         and locate(q.text, cache.setdefault(d, normalize(s.text))) is not None]
            if elsewhere:
                res.failures.append(Failure("quote_wrong_doc",
                                            f"quote is not in {q.doc_id} but is in {', '.join(elsewhere)}: {q.text!r}"))
            else:
                res.failures.append(Failure("quote_not_found", f"quote not found in {q.doc_id}: {q.text!r}"))
            continue
        ev.doc_id = q.doc_id
        ev.text = src.text[ev.start:ev.end]
        res.evidence.append(ev)
    if res.failures:
        return res

    # minimum evidence
    joined = " … ".join(e.text for e in res.evidence)
    n_words = len(re.findall(r"\w+", joined))
    if n_words < MIN_EVIDENCE_WORDS:
        res.failures.append(Failure("evidence_too_short",
                                    f"quoted evidence has {n_words} words; at least {MIN_EVIDENCE_WORDS} required"))
    claim_entities = extract(claim)
    # The claim's entities are checked separately, so they don't count as shared content. On the
    # evidence side only numbers/dates/amounts are excluded: a capitalized word there ("Click on the
    # Blue Arrow") may be an ordinary word in the claim.
    claim_stems = _content_stems(claim, [(e.start, e.end) for e in claim_entities])
    ev_stems = _content_stems(joined, [(e.start, e.end) for e in extract(joined) if e.kind != "proper"])
    need = min(MIN_SHARED_CONTENT_WORDS, len(claim_stems))
    shared = claim_stems & ev_stems
    if len(shared) < need:
        res.failures.append(Failure("evidence_off_topic",
                                    f"evidence shares {len(shared)} content word(s) with the claim; {need} required"))

    # reference backstop
    if proposed_verdict == "supported" and PRONOUN.search(claim) and not any(e.kind == "proper" for e in claim_entities):
        res.failures.append(Failure("unresolved_reference",
                                    f"claim uses {PRONOUN.search(claim).group(0)!r} without naming who or what it refers to"))

    # check 2
    kinds = None if proposed_verdict == "supported" else {"proper"}
    res.checked_entities = check_entities(claim, joined, kinds)
    for ce in res.checked_entities:
        if not ce["found"]:
            res.failures.append(Failure("entity_missing",
                                        f"{ce['kind']} {ce['text']!r} from the claim is not in the quoted evidence"))
    if not res.failures:
        res.verdict = proposed_verdict
    return res
