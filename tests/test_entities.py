"""Entity extraction and equivalence, on RAGTruth train-split excerpts (record ids in comments)."""
from decimal import Decimal

import pytest

from groundcheck.entities import extract, matches
from groundcheck.normalize import norm


def kinds(text):
    return [(e.kind, e.text) for e in extract(text)]


def found(claim_text, span_text):
    """{entity text: found?} for every entity in claim_text, checked against span_text."""
    se = extract(span_text)
    return {e.text: matches(e, se, norm(span_text)) for e in extract(claim_text)}


def test_currency_attached_suffix_equals_scale_word(ex):
    # 132: response "$1.2m", source "$1.2 million"
    assert found(ex["mclean_response"], ex["mclean_source"])["$1.2m"]


def test_million_equals_comma_form(ex):
    # 4242: response "1.1 million residents", source "1,100,000 residents"
    assert found(ex["gaza_response"], ex["gaza_source"])["1.1 million"]


def test_percent_sign_equals_percent_word(ex):
    # 2305: response "17.2%", source "17.2 percent"
    f = found(ex["drinking_response"], ex["drinking_source"])
    assert f["17.2%"] and f["2005"] and f["2012"]


def test_number_word_equals_digit_but_different_number_does_not(ex):
    # 64: response "injured 5 people", source "Five out of six people were injured"
    assert found("injured 5 people", ex["fujian_source"])["5"]
    assert not found("injured 7 people", ex["fujian_source"])["7"]


def test_different_amount_is_missing(ex):
    # 494: response "450,000 homes", source "a quarter of a million ... homes" (gold: Evident Conflict)
    assert found(ex["storm_response"], ex["storm_source"])["450,000"] is False


def test_dates_partial_claim_matches_fuller_span_but_not_reverse(ex):
    # 131: source "April 15, 1912"; response "April 8 ... in 1912" (gold: Evident Conflict)
    f = found(ex["titanic_response"], ex["titanic_source"])
    assert f["1912"] is True
    assert f["April 8"] is False
    # 2: source "before February 7" has no year, so a claim with a year is not covered
    assert found("February 7, 2022", ex["frank_source"])["February 7, 2022"] is False
    assert found("February 7", ex["frank_source"])["February 7"] is True


def test_proper_noun_swap_is_missing(ex):
    # 10: response is about Andrew Getty; source gives Gordon Getty's net worth (gold: Evident Conflict)
    f = found("Andrew Getty's net worth was estimated to be $2.1 billion.", ex["getty_source"])
    assert f["Getty's"] and f["$2.1 billion"]
    assert f["Andrew"] is False


def test_sentence_initial_common_words_are_not_proper_nouns(ex):
    ks = kinds(ex["duggar_response"])  # "He is the youngest Duggar son ... Counting On ..."
    assert ("proper", "He") not in ks
    assert ("proper", "Duggar") in ks and ("proper", "Counting") in ks


def test_values():
    (e,) = extract("$1.2m")
    assert e.value == ("USD", Decimal("1.2E+6"))
    (e,) = extract("April 15, 1912")
    assert e.value == (1912, 4, 15)


@pytest.mark.parametrize("text", ["in the 1950s and 60s", "No.7", "on 2.9.14", "a 3.5-4.2 range", "$5,000.50.75"])
def test_no_digit_goes_unchecked(text):
    digits = "".join(c for c in text if c.isdecimal())
    covered = "".join(c for e in extract(text) for c in e.text if c.isdecimal())
    assert covered == digits


def test_dotted_digit_strings_do_not_crash_and_match_exactly():
    # found by sweeping RAGTruth train: "2.9.14" is not a decimal number
    (e,) = extract("on 2.9.14")
    assert e.value == "2.9.14"
    assert found("on 2.9.14", "dated 2.9.14")["2.9.14"]
    assert not found("on 2.9.14", "dated 2.9.15")["2.9.14"]
