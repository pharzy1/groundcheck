"""The verifier: a proposed verdict counts only when its quotes exist and cover the claim's entities.

Claims and sources are RAGTruth train-split excerpts (record ids in comments). The proposed verdicts
and quotes stand in for a judge's output: they are the inputs whose handling is being tested.
"""
import pytest

from groundcheck.types import Quote, Source
from groundcheck.verify import MIN_QUOTE_WORDS, verify


def S(**docs):
    return {k: Source(k, v) for k, v in docs.items()}


def codes(r):
    return [f.code for f in r.failures]


# --- supported ---------------------------------------------------------------------------------

def test_supported_with_equivalent_percent_passes(ex):
    # 2305 (no hallucination labeled in this sentence)
    src = S(doc=ex["drinking_source"])
    r = verify(ex["drinking_response"], "supported", [Quote("doc", ex["drinking_source"])], src)
    assert r.verdict == "supported", r.failures
    assert {c["text"] for c in r.checked_entities} >= {"17.2%", "2005", "2012", "Washington"}


def test_supported_across_two_quotes_passes_and_records_offsets(ex):
    # 132: "American Pie" is in the first source sentence, "$1.2 million" and "auction" in the second
    src = S(doc=ex["mclean_source"])
    quotes = [Quote("doc", "That's some rich \"American Pie.\""),
              Quote("doc", "The lyrics to the famed Don McLean song sold for $1.2 million Tuesday morning at an auction held by Christie's.")]
    r = verify(ex["mclean_response"], "supported", quotes, src)
    assert r.verdict == "supported", r.failures
    for ev in r.evidence:
        assert ex["mclean_source"][ev.start:ev.end] == ev.text


def test_quote_with_straight_apostrophe_is_found_in_curly_source_and_returns_original_text(ex):
    # 5570: source "hasn’t" (curly); a judge typically reproduces it as "hasn't"
    src = S(doc=ex["duggar_source"])
    r = verify(ex["duggar_response"], "supported", [Quote("doc", ex["duggar_response"])], src)
    assert r.verdict == "supported", r.failures
    assert "hasn’t" in r.evidence[0].text


def test_supported_blocked_when_number_differs(ex):
    # 494, gold Evident Conflict: 450,000 vs "a quarter of a million"
    src = S(doc=ex["storm_source"])
    r = verify(ex["storm_response"], "supported", [Quote("doc", ex["storm_source"])], src)
    assert r.verdict == "unsupported"
    assert any(f.code == "entity_missing" and "450,000" in f.message for f in r.failures)


def test_supported_blocked_when_date_differs(ex):
    # 131, gold Evident Conflict: April 8 vs April 15, 1912
    src = S(doc=ex["titanic_source"])
    r = verify(ex["titanic_response"], "supported", [Quote("doc", "The Titanic sank on April 15, 1912.")], src)
    assert r.verdict == "unsupported"
    assert any("April 8" in f.message for f in r.failures)


def test_supported_blocked_when_person_differs(ex):
    # 10, gold Evident Conflict, with the pronoun resolved as a claim splitter would write it
    src = S(doc=ex["getty_source"])
    r = verify("Andrew Getty's net worth was estimated to be $2.1 billion.", "supported",
               [Quote("doc", ex["getty_source"])], src)
    assert r.verdict == "unsupported"      # library rule failure: unsupported
    assert any(f.code == "name_missing" and "Andrew" in f.message for f in r.failures)


def test_unresolved_pronoun_is_refused(ex):
    # 10 again, with the response's own wording "His net worth ...": nothing in the claim names the
    # person, so the entity check alone could not catch the Andrew/Gordon swap. The reference
    # backstop refuses "supported" (gold: Evident Conflict).
    src = S(doc=ex["getty_source"])
    r = verify(ex["getty_response"], "supported", [Quote("doc", ex["getty_source"])], src)
    assert r.verdict == "unsupported"      # library rule failure: unsupported
    assert codes(r) == ["unresolved_reference"]


# --- check 1 failures ---------------------------------------------------------------------------

def test_quote_not_in_source(ex):
    src = S(doc=ex["storm_source"])
    r = verify(ex["storm_response"], "supported", [Quote("doc", ex["storm_response"])], src)
    assert codes(r) == ["quote_not_found"] and r.verdict == "unsupported"


def test_quote_with_ellipsis_is_not_verbatim(ex):
    src = S(doc=ex["mclean_source"])
    q = "The lyrics to the famed Don McLean song ... at an auction held by Christie's."
    assert codes(verify("The lyrics sold at auction.", "supported", [Quote("doc", q)], src)) == ["quote_not_found"]


def test_quote_from_wrong_or_unknown_document(ex):
    src = S(a=ex["storm_source"], b=ex["getty_source"])
    claim = ex["drinking_response"]
    assert codes(verify(claim, "supported", [Quote("a", ex["getty_source"])], src)) == ["quote_wrong_doc"]
    assert codes(verify(claim, "supported", [Quote("a", ex["drinking_source"])], src)) == ["quote_not_found"]
    assert codes(verify(claim, "supported", [Quote("zzz", ex["getty_source"])], src)) == ["unknown_doc"]


def test_no_quotes_and_short_quotes(ex):
    src = S(doc=ex["getty_source"])
    assert codes(verify("Gordon Getty is rich.", "supported", [], src)) == ["no_quotes"]
    short = "Gordon Getty"
    assert len(short.split()) < MIN_QUOTE_WORDS
    assert codes(verify("Gordon Getty is rich.", "supported", [Quote("doc", short)], src)) == ["quote_too_short"]


# --- contradicted -------------------------------------------------------------------------------

def test_contradicted_accepted_with_different_number_when_subject_matches(ex):
    # 494: the contradicting sentence names Sydney; its number differs from the claim's, as it should
    src = S(doc=ex["storm_source"])
    r = verify(ex["storm_response"], "contradicted", [Quote("doc", ex["storm_source"])], src)
    assert r.verdict == "contradicted", r.failures
    assert all(c["kind"] == "proper" for c in r.checked_entities)


def test_contradicted_rejected_when_quote_is_about_something_else(ex):
    # quote is real but does not mention Sydney: not accepted as a contradiction
    src = S(doc=ex["storm_source"])
    q = Quote("doc", "About a quarter of a million Australian homes and businesses have no power")
    r = verify(ex["storm_response"], "contradicted", [q], src)
    assert r.verdict == "unsupported"
    assert any("Sydney" in f.message for f in r.failures)


# --- other verdicts -----------------------------------------------------------------------------

def test_unsupported_stays_unsupported(ex):
    r = verify(ex["storm_response"], "unsupported", [], S(doc=ex["storm_source"]))
    assert r.verdict == "unsupported" and r.passed


@pytest.mark.parametrize("checkable,expected", [(True, "unsupported"), (False, "not_checkable")])
def test_not_checkable_only_when_marked_uncheckable_upstream(ex, checkable, expected):
    r = verify(ex["storm_response"], "not_checkable", [], S(doc=ex["storm_source"]), checkable=checkable)
    assert r.verdict == expected


def test_unknown_verdict_is_unsupported(ex):
    r = verify(ex["storm_response"], "partially_supported", [Quote("doc", ex["storm_source"])], S(doc=ex["storm_source"]))
    assert r.verdict == "unsupported" and codes(r) == ["invalid_verdict"]
