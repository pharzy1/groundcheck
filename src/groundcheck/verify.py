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

  Anchors (judge-v3): a quote may refer to a name by pronoun or short form ("It's not allowed ...").
          The judge may add an anchor quote that names it. An anchor must be found verbatim in the
          same document, inside the same sentence as an evidence quote or the ANCHOR_WINDOW sentences
          before it (by source offsets); otherwise anchor_too_far. Anchors only supply proper nouns
          for check 2; they never count as evidence for numbers, dates, minimum length or overlap.
  Missing parts (judge-v2+): the judge lists every part of the claim its quotes don't state. A
          non-empty list makes "supported" fail (judge_missing_parts).
  Name equivalence: a multi-word name matches its 3+ letter acronym and vice versa, and a small
          demonym table applies (entities.equivalent_names); acronyms=False turns this off.

  supported      -> check 1, anchors, missing parts, minimum evidence, supported check 2, reference backstop
  contradicted   -> check 1, anchors, minimum evidence, contradicted check 2
  not_checkable  -> allowed only when the claim was marked checkable=False upstream (opinion, advice,
                    meta-statement); otherwise the claim is checkable and becomes unsupported
  unsupported    -> stays unsupported (no evidence needed)

Library status (2026-12-16). groundcheck's own verdicts no longer use these rules: on RAGTruth dev
they refused many correct claims and caught almost no hallucinations (results/dev/final-decision.json).
They stay in the library (citecheck uses them). verify() applies all of them; any failure makes the
verdict "unsupported". locate_quotes() is the only check groundcheck's verdicts use.

Surname rule (surname_rule=True, soft-check relief): a multi-word name in the claim ("Sumarti
Ningsih") counts as matched if the quotes contain its surname ("Ningsih"), the full name appears
earlier in the same document than the quote, and no other full name in that document ends in the
same surname ("Andrew Getty" vs "Gordon Getty": no relief).

Known blind spot: negation and other meaning changes that keep the same words and entities ("rose"
vs "did not rise") pass these checks; only the judge can catch them.
"""
from __future__ import annotations

import re

from .entities import equivalent_names, extract, matches, name_runs, _key
from .normalize import Normalized, normalize
from .sentences import index_of, sentences
from .types import VERDICTS, Evidence, Failure, Quote, Source, VerifyResult

ANCHOR_WINDOW = 2              # default: anchor may sit in the evidence quote's sentence or this many before
                               # (anchor_window="paragraph": anywhere in the quote's paragraph, by line breaks)
NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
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


def locate_all(quote: str, doc: Normalized) -> list[tuple[int, int]]:
    """Every occurrence of `quote` (after normalization) in a normalized source, as original offsets."""
    q = normalize(quote).text
    out, i = [], doc.text.find(q) if q else -1
    while i >= 0:
        out.append(doc.span(i, i + len(q)))
        i = doc.text.find(q, i + 1)
    return out


def check_entities(claim: str, evidence_text: str, kinds: set[str] | None = None, anchor_text: str = "",
                   acronyms: bool = True, surname_found: set[int] | None = None) -> list[dict]:
    """For each entity in the claim (optionally only some kinds): is it in the evidence text?
    Proper nouns may also come from anchor_text, or (acronyms=True) through a name equivalence."""
    span_entities = extract(evidence_text)
    span_norm = normalize(evidence_text).text
    names_text = evidence_text + (" … " + anchor_text if anchor_text else "")
    names_norm = normalize(names_text).text
    claim_entities = extract(claim)
    equiv = equivalent_names(claim, claim_entities, names_text) if acronyms else set()
    out = []
    for i, e in enumerate(claim_entities):
        if kinds is not None and e.kind not in kinds:
            continue
        if e.kind == "proper":
            if matches(e, span_entities, span_norm):
                via = "evidence"
            elif anchor_text and matches(e, [], names_norm):
                via = "anchor"
            elif i in equiv:
                via = "equivalence"
            elif surname_found and i in surname_found:
                via = "surname"
            else:
                via = None
        else:
            via = "evidence" if matches(e, span_entities, span_norm) else None
        out.append({"kind": e.kind, "text": e.text, "found": via is not None, "via": via})
    return out


def _paragraphs(text: str) -> list[tuple[int, int]]:
    out, start = [], 0
    for m in re.finditer(r"\n+", text):
        out.append((start, m.start()))
        start = m.end()
    out.append((start, len(text)))
    return out


def surname_relief(claim: str, claim_entities, evidence: list[Evidence], sources: dict[str, Source],
                   cache: dict[str, Normalized]) -> set[int]:
    """Indexes of claim proper nouns matched by the surname rule (see module docstring)."""
    found = set()
    for a, b, words in name_runs(claim):
        keys = [_key(w) for w in words]
        core = [k for k in keys if k.replace(".", "") not in NAME_SUFFIXES]
        if len(core) < 2:
            continue
        first, surname = core[0], core[-1]
        full = re.sub(r"['’]s$", "", claim[a:b])
        for ev in evidence:
            ev_keys = {_key(m.group(0)) for m in re.finditer(r"[A-Za-z][\w.'’&-]*", ev.text)}
            if surname not in ev_keys:
                continue
            doc = sources[ev.doc_id].text
            earlier = [s for s, _ in locate_all(full, cache[ev.doc_id]) if s < ev.start]
            if not earlier:
                continue
            clash = [w for _, _, w in name_runs(doc)
                     if [_key(x) for x in w if _key(x).replace(".", "") not in NAME_SUFFIXES][-1:] == [surname]
                     and _key(w[0]) != first]
            if clash:
                continue
            found |= {i for i, e in enumerate(claim_entities) if e.kind == "proper" and a <= e.start < b}
            break
    return found


def verify(claim: str, proposed_verdict: str, quotes: list[Quote], sources: dict[str, Source],
           checkable: bool = True, _normalized: dict[str, Normalized] | None = None,
           missing_parts: list[str] | None = None, anchors: list[Quote] | None = None,
           acronyms: bool = True, anchor_window: int | str = ANCHOR_WINDOW,
           surname_rule: bool = False) -> VerifyResult:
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

    # anchors
    anchor_texts = []
    for a in anchors or []:
        src = sources.get(a.doc_id)
        if src is None:
            res.failures.append(Failure("unknown_doc", f"anchor cites unknown document {a.doc_id!r}"))
            continue
        hits = locate_all(a.text, cache[a.doc_id] if a.doc_id in cache else cache.setdefault(a.doc_id, normalize(src.text)))
        if not hits:
            res.failures.append(Failure("anchor_not_found", f"anchor not found in {a.doc_id}: {a.text!r}"))
            continue
        sents = _paragraphs(src.text) if anchor_window == "paragraph" else sentences(src.text)
        back = 0 if anchor_window == "paragraph" else int(anchor_window)
        allowed = []
        for ev in res.evidence:
            if ev.doc_id == a.doc_id:
                lo, hi = index_of(sents, ev.start) - back, index_of(sents, ev.end - 1)
                allowed.append((lo, hi if anchor_window != "paragraph" else lo))
        ok = [(s, e) for s, e in hits
              if any(lo <= index_of(sents, s) and index_of(sents, e - 1) <= hi for lo, hi in allowed)]
        if not ok:
            where = "the evidence quote's paragraph" if anchor_window == "paragraph" else \
                f"{anchor_window} sentences before an evidence quote"
            res.failures.append(Failure("anchor_too_far", f"anchor {a.text!r} is not within {where}"))
            continue
        s, e = ok[0]
        res.anchors.append(Evidence(a.doc_id, s, e, src.text[s:e], len(hits)))
        anchor_texts.append(src.text[s:e])

    # missing parts
    if proposed_verdict == "supported" and missing_parts:
        res.failures.append(Failure("judge_missing_parts",
                                    "judge says the quotes don't state: " + "; ".join(repr(m) for m in missing_parts)))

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
    relief = surname_relief(claim, claim_entities, res.evidence, sources, cache) if surname_rule else set()
    res.checked_entities = check_entities(claim, joined, kinds, anchor_text=" … ".join(anchor_texts), acronyms=acronyms,
                                          surname_found=relief)
    for ce in res.checked_entities:
        if not ce["found"]:
            code = "name_missing" if ce["kind"] == "proper" else "entity_missing"
            res.failures.append(Failure(code, f"{ce['kind']} {ce['text']!r} from the claim is not in the quoted evidence"))
    if not res.failures:
        res.verdict = proposed_verdict
    return res


def locate_quotes(quotes: list[Quote], sources: dict[str, Source],
                  _normalized: dict[str, Normalized] | None = None) -> tuple[list[Evidence], list[dict]]:
    """The one check in groundcheck's verdicts: each quote must be found verbatim (after
    normalization) in the document it cites. Returns (verified evidence with offsets, dropped quotes
    with a reason: unknown_doc | quote_wrong_doc | quote_not_found | empty_quote)."""
    cache = _normalized or {}
    ok, dropped = [], []
    for q in quotes:
        src = sources.get(q.doc_id)
        if not q.text.strip():
            dropped.append({"doc_id": q.doc_id, "text": q.text, "code": "empty_quote"})
            continue
        if src is None:
            dropped.append({"doc_id": q.doc_id, "text": q.text, "code": "unknown_doc"})
            continue
        doc = cache.get(q.doc_id) or normalize(src.text)
        ev = locate(q.text, doc)
        if ev is None:
            other = next((s.id for s in sources.values() if s.id != q.doc_id and locate(q.text, s)), None)
            dropped.append({"doc_id": q.doc_id, "text": q.text,
                            "code": "quote_wrong_doc" if other else "quote_not_found", **({"found_in": other} if other else {})})
            continue
        ok.append(Evidence(doc_id=src.id, start=ev.start, end=ev.end, text=src.text[ev.start:ev.end], occurrences=ev.occurrences))
    return ok, dropped
