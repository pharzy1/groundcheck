"""Mutation tests: test code, not accuracy; never used in any metric.

Each test edits a real RAGTruth train-split excerpt (tests/fixtures/ragtruth_excerpts.json) by hand
to attack one verifier rule. The edited strings are test inputs written for this file; they are not
data, are not labelled, and are never loaded by eval/.
"""
import itertools
import json
from pathlib import Path

import pytest

from groundcheck.entities import extract, matches
from groundcheck.normalize import norm, normalize
from groundcheck.types import Quote, Source
from groundcheck.verify import MIN_EVIDENCE_WORDS, MIN_SHARED_CONTENT_WORDS, check_entities, locate, verify

EXCERPTS = json.loads((Path(__file__).parent / "fixtures/ragtruth_excerpts.json").read_text())
SOURCES = {k: v["text"] for k, v in EXCERPTS.items() if v["field"] == "source"}


def run(claim, src_text, quote=None, verdict="supported"):
    return verify(claim, verdict, [Quote("d", quote or src_text)], {"d": Source("d", src_text)})


def codes(r):
    return {f.code for f in r.failures}


# 1. tiny-quote loophole --------------------------------------------------------------------------

def test_quote_of_only_the_entities_is_refused(ex):
    # 131: "April 15, 1912" is a real 3-word quote holding every entity of the claim
    claim = "The ship sank on April 15, 1912."
    r = run(claim, ex["titanic_source"], quote="Titanic sank on April 15, 1912")
    assert r.verdict == "supported"          # control: a real covering quote passes
    r = run(claim, ex["titanic_source"], quote="April 15, 1912")
    assert r.verdict == "unsupported" and "evidence_too_short" in codes(r)
    r = run("The ship was christened on April 14, 1912.", ex["titanic_source"], quote="is dated April 14, 1912")
    assert r.verdict == "unsupported" and codes(r) == {"evidence_off_topic"}


def test_quote_with_all_entities_but_about_something_else_is_refused(ex):
    # 10: every entity of the mutated claim is in the quote, but the quote says nothing about fraud
    claim = "Gordon Getty, 81, was charged with $2.1 billion fraud, Forbes said."
    r = run(claim, ex["getty_source"])
    assert r.verdict == "unsupported" and codes(r) == {"evidence_off_topic"}
    assert MIN_EVIDENCE_WORDS == 4 and MIN_SHARED_CONTENT_WORDS == 1


# 2. wrong document ------------------------------------------------------------------------------

def test_real_quote_attributed_to_wrong_document(ex):
    srcs = {"getty": Source("getty", ex["getty_source"]), "storm": Source("storm", ex["storm_source"])}
    r = verify("Gordon Getty has a net worth of $2.1 billion.", "supported",
               [Quote("storm", ex["getty_source"])], srcs)
    assert r.verdict == "unsupported" and codes(r) == {"quote_wrong_doc"}
    assert "getty" in r.failures[0].message


# 3. unresolved pronouns -------------------------------------------------------------------------

@pytest.mark.parametrize("claim", [
    "His net worth was estimated to be $2.1 billion.",            # 10, response wording
    "Their net worth was $2.1 billion, according to Forbes.",     # names Forbes, but not whose worth
])
def test_pronoun_claims(ex, claim):
    r = run(claim, ex["getty_source"])
    if any(e.kind == "proper" for e in extract(claim)):
        # a proper noun is present, so the backstop does not fire: documented gap ("Forbes" is named,
        # the person is not). Resolving pronouns is the splitter's job.
        assert r.verdict == "supported"
    else:
        assert codes(r) == {"unresolved_reference"}


def test_pronoun_backstop_does_not_fire_on_named_claims(ex):
    assert run("Gordon Getty, 81, has a net worth of $2.1 billion, according to Forbes.",
               ex["getty_source"]).verdict == "supported"


# 4. entity swaps -------------------------------------------------------------------------------

def _pool():
    """Every entity in every source excerpt, keyed by kind."""
    pool = {}
    for name, text in SOURCES.items():
        for e in extract(text):
            pool.setdefault(e.kind, []).append((name, e))
    return pool


def _swaps():
    """(excerpt, original entity, replacement text): one entity of a source sentence replaced by a
    same-kind entity from a different excerpt. Percent has only one excerpt, so other excerpts'
    plain numbers get a % sign. Replacements already present (in an equivalent form) in the source
    are skipped, since they would not change the claim's meaning."""
    pool = _pool()
    pool["percent"] = pool.get("percent", []) + [(n, e) for n, e in pool["number"]]
    out = []
    for name, text in SOURCES.items():
        src_ents = extract(text)
        src_norm = norm(text)
        for e in src_ents:
            kind = "number" if e.kind == "decade" else e.kind
            for other, r in pool.get(kind, []):
                if other == name:
                    continue
                rep = f"{r.text}%" if e.kind == "percent" and r.kind == "number" else r.text
                (re_,) = [x for x in extract(rep) if x.start == 0] or [None]
                if re_ is None or matches(re_, src_ents, src_norm):
                    continue
                if all(c["found"] for c in check_entities(rep, text)):  # present via acronym/demonym table
                    continue
                out.append((name, e, rep))
    return out


SWAPS = _swaps()


def test_unmutated_source_sentences_pass():
    for name, text in SOURCES.items():
        if not any(e.kind == "proper" for e in extract(text)) and "he " in text.lower():
            continue
        assert run(text, text).verdict == "supported", name


def test_every_entity_swap_is_refused():
    refused, by_kind = 0, {}
    for name, e, rep in SWAPS:
        text = SOURCES[name]
        claim = text[:e.start] + rep + text[e.end:]
        r = run(claim, text)
        by_kind.setdefault(e.kind, [0, 0])
        by_kind[e.kind][1] += 1
        if r.verdict != "supported":
            refused += 1
            by_kind[e.kind][0] += 1
        if e.kind != "proper":
            assert r.verdict == "unsupported", (claim, r.failures)   # number/date/amount swaps are hard
        else:
            assert r.verdict in ("unsupported", "unverified")       # name swaps are soft at worst
    print(f"\nentity swaps refused: {refused}/{len(SWAPS)}; by kind (refused, total): {by_kind}")
    assert len(SWAPS) > 100
    assert refused == len(SWAPS)


# 5. negation: known blind spot ------------------------------------------------------------------

NEGATIONS = [
    # (excerpt, original phrase, mutated phrase)
    ("drinking_source", "rose 17.2 percent", "did not rise 17.2 percent"),
    ("fujian_source", "were injured", "were not injured"),
    ("getty_source", "has a net worth", "does not have a net worth"),
    ("duggar_source", "hasn’t been featured", "has been featured"),
    ("storm_source", "have no power", "have power"),
]


@pytest.mark.parametrize("name,old,new", NEGATIONS)
def test_negation_passes_deterministic_checks_known_blind_spot(name, old, new):
    text = SOURCES[name]
    assert old in text
    claim = text.replace(old, new)
    # The meaning is reversed, yet every deterministic check passes: the words and entities are all
    # still there. Only the judge can catch this. Listed under Limitations in the README.
    assert run(claim, text).verdict == "supported"


# 6. sentence starters, months and days --------------------------------------------------------

@pytest.mark.parametrize("word", ["The", "However", "In", "Moreover", "According", "This", "On",
                                  "Monday", "Tuesday", "Sunday", "Overall", "Additionally"])
def test_sentence_starters_and_weekdays_are_not_required_proper_nouns(word):
    assert not [e for e in extract(f"{word} the storm battered Sydney.") if e.text == word and e.kind == "proper"]


@pytest.mark.parametrize("month", ["January", "April", "June", "August", "December"])
def test_month_names_are_dates_not_proper_nouns(month):
    (e,) = [e for e in extract(f"{month} saw a storm.") if e.text == month]
    assert e.kind == "date"


def test_starter_words_do_not_block_support(ex):
    claim = "However, in the end the Titanic sank on April 15, 1912."
    assert run(claim, ex["titanic_source"]).verdict == "supported"


def test_month_is_checked_as_a_date(ex):
    assert run("In April 1912, the Titanic sank.", ex["titanic_source"]).verdict == "supported"
    r = run("In March 1912, the Titanic sank.", ex["titanic_source"])
    assert r.verdict == "unsupported" and "entity_missing" in codes(r)


# 7. whitespace and hyphenation in sources -----------------------------------------------------

def test_nbsp_zero_width_and_line_break_hyphen_in_source(ex):
    clean = ex["drinking_source"]
    dirty = (clean.replace("Heavy drinking", "Heavy drinking")
                  .replace("Americans", "Ameri​cans")
                  .replace("Evaluation", "Evalu-\nation")
                  .replace("between 2005", "between\n\n  2005"))
    assert dirty != clean
    ev = locate(clean, Source("d", dirty))
    assert ev is not None and ev.start == 0 and ev.end == len(dirty)
    assert ev.text == dirty                                   # offsets point at the dirty original
    r = run(clean, dirty, quote=clean)
    assert r.verdict == "supported", r.failures


def test_line_break_hyphen_mid_quote_maps_back_exactly(ex):
    dirty = ex["drinking_source"].replace("Evaluation", "Evalu-\nation")
    ev = locate("Institute for Health Metrics and Evaluation", Source("d", dirty))
    assert dirty[ev.start:ev.end] == "Institute for Health Metrics and Evalu-\nation"


def test_hyphen_between_letters_is_ignored_but_dash_between_numbers_is_not():
    assert normalize("well-known").text == normalize("wellknown").text
    assert normalize("2005-2012").text != normalize("20052012").text
