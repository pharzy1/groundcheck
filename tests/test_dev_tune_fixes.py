"""Tests for the dev-tune fixes, on excerpts from dev-tune records 53, 194 and 12305 and the claims
the Milestone 2 run produced for them (record ids in comments). Strings marked "mutation" are edits
written for this file: test code, never used in any metric."""
import pytest

from groundcheck.entities import extract
from groundcheck.sentences import sentences
from groundcheck.split import Claim, added_names, split, uncovered, uncovered_sentences
from groundcheck.types import Quote, Source
from groundcheck.verify import ANCHOR_WINDOW, verify


def S(**docs):
    return {k: Source(k, v) for k, v in docs.items()}


def codes(r):
    return {f.code for f in r.failures}


# 1. coverage -------------------------------------------------------------------------------------

def test_coverage_finds_the_sentence_the_splitter_skipped(ex):
    # 12305, Milestone 2 (split-v1): no claim covered step 7
    a = ex["outlook_response"]
    covered_steps = ["1. Open Outlook and click on the File tab.",
                     "2. Click on Options in the menu list on the left side of the Account Information screen.",
                     "3. On the Outlook Options dialog box, click on Mail in the list of options on the left side of the dialog box.",
                     "4. On the Mail screen, click on Signatures in the Compose messages section.",
                     "5. Click on New under the Select signature to edit box on the Signatures and Stationery dialog box.",
                     "6. Enter a descriptive name for the signature in the edit box and click OK.",
                     "8. Click on the signature you just created to apply it to your email.",
                     "Alternatively, you can also set up signatures by clicking on the Signature button in the toolbar while composing an email, then selecting Signatures from the menu and creating a new signature.",
                     "Sure! Here's how you can set up signatures in Outlook based on the given passages:",
                     "I hope that helps! Let me know if you have any further questions."]
    spans = [(a.index(s), a.index(s) + len(s)) for s in covered_steps]
    regions = uncovered(a, spans)
    assert [a[x:y] for x, y in regions] == ["In the Mail screen, click on Signatures in the Compose messages section again"]
    assert uncovered_sentences(a, regions) == ["7. In the Mail screen, click on Signatures in the Compose messages section again."]


def test_glue_words_and_list_markers_are_not_unchecked():
    a = "1. The plant grows fast.\n2. However, it needs water, and it needs sun."
    spans = [(a.index("The plant"), a.index("fast.") + 5), (a.index("it needs water"), a.index("water") + 5),
             (a.index("it needs sun"), len(a) - 1)]
    assert uncovered(a, spans) == []


# 2. missing parts ------------------------------------------------------------------------------

def test_missing_parts_force_unsupported(ex):
    # 194-[3]: judge said supported while noting "'rushed' is not explicitly stated"
    src = S(article=ex["villa_source"])
    claim = "The family became sick at the villa and were rushed to the villa hospital."  # mutation: keeps overlap
    q = [Quote("article", ex["villa_source"])]
    assert "judge_missing_parts" not in codes(verify(claim, "supported", q, src))
    r = verify(claim, "supported", q, src, missing_parts=["rushed"])
    assert r.verdict == "unsupported" and "judge_missing_parts" in codes(r)
    # missing parts never block a contradiction
    r = verify("Paramedics were never called to the villa.", "contradicted", q, src, missing_parts=["never"])
    assert "judge_missing_parts" not in codes(r)


# 3. not_checkable ------------------------------------------------------------------------------

class _Recorded:
    """Returns a recorded splitter output instead of calling the API."""
    def __init__(self, claims):
        self.claims = claims

    def json(self, **kw):
        return {"data": {"claims": self.claims}}


ATTORNEY = "The family's attorney has stated that the responsible parties will be held accountable."  # 194-[11]
ANSWER_194_TAIL = "The family's attorney has stated that many questions remain and that the responsible parties will be held accountable."


@pytest.mark.parametrize("version,checkable", [("split-v1", False), ("split-v2", True), ("split-v4", True)])
def test_reported_statement_is_checkable(version, checkable):
    span = {"answer_spans": [ANSWER_194_TAIL]} if version == "split-v4" else {"answer_span": ANSWER_194_TAIL}
    claims, _ = split(ANSWER_194_TAIL, _Recorded([{"claim": ATTORNEY, "checkable": False, **span}]), version)
    assert claims[0].checkable is checkable
    assert claims[0].forced_checkable is (version != "split-v1")


def test_greeting_stays_not_checkable():
    a = "I hope that helps! Let me know if you have any further questions."   # 12305
    claims, _ = split(a, _Recorded([{"claim": "The assistant hopes the instructions are helpful.",
                                    "answer_span": a, "checkable": False}]), "split-v2")
    assert claims[0].checkable is False


# 4. anchors ------------------------------------------------------------------------------------

def test_anchor_in_previous_sentence_supplies_the_name(ex):
    # 194: "It's not allowed to be used indoors." follows a sentence naming "the pesticide"
    src = S(article=ex["indoors_source"])
    claim = "The pesticide restricted in the United States is not allowed to be used indoors."
    q = [Quote("article", "It's not allowed to be used indoors.")]
    r = verify(claim, "supported", q, src)
    assert codes(r) == {"entity_missing"}   # "United States" is not in the evidence quote
    r = verify(claim, "supported", q, src, anchors=[Quote("article", "restricted in the United States")])
    assert r.verdict == "supported", r.failures
    assert r.anchors[0].text == "restricted in the United States"


def _doc_with_gap(ex, gap):
    """mutation: the 'Jackson' sentence of 5570, then `gap` unrelated real sentences, then 'He is ...'."""
    first, second = ex["duggar_source"].split(". ", 1)
    filler = [ex["getty_source"], ex["storm_source"], ex["fujian_source"], ex["villa_source"], ex["jutting_source"]]
    return " ".join([first + "."] + filler[:gap] + [second])


@pytest.mark.parametrize("gap,ok", [(0, True), (1, True), (2, False), (4, False)])
def test_anchor_window(ex, gap, ok):
    # gap=0: anchor is 1 sentence before; gap=1: 2 before (allowed); gap=2: 3 before (rejected)
    doc = _doc_with_gap(ex, gap)
    assert len(sentences(doc)) == gap + 2
    src = S(d=doc)
    claim = "Jackson is the youngest Duggar son."
    r = verify(claim, "supported", [Quote("d", "He is the youngest Duggar son")], src,
               anchors=[Quote("d", "Seeing Jackson sitting on a chair")])
    assert (r.verdict == "supported") is ok, r.failures
    if not ok:
        assert "anchor_too_far" in codes(r)
    assert ANCHOR_WINDOW == 2


def test_anchor_never_supplies_numbers(ex):
    src = S(d=ex["jutting_source"] + " " + ex["getty_source"])
    r = verify("Rurik Jutting, 81, was charged with two counts of murder.", "supported",
               [Quote("d", "Rurik Jutting, was charged with two counts of murder.".replace("Rurik Jutting, ", "Briton Rurik Jutting, "))],
               src, anchors=[Quote("d", "Gordon Getty, 81")])
    assert any(c["text"] == "81" and not c["found"] for c in r.checked_entities)


# 5. splitter wording: added names ---------------------------------------------------------------

def test_added_names_log(ex):
    a = ex["outlook_response"]
    assert added_names("The U.S. Outlook Options dialog box has a Mail option.", "The U.S. agency. " + a) == []
    assert added_names("In Microsoft Outlook, click Options.", a) == ["Microsoft"]   # mutation


# 6. acronyms and demonyms ------------------------------------------------------------------------

@pytest.mark.parametrize("claim", [
    "The U.S. Environmental Protection Agency (EPA) has preliminarily tested the villa.",                    # 194-[4]
    "The U.S. Environmental Protection Agency (EPA) found evidence of the presence of methyl bromide in the villa.",  # 194-[5]
])
def test_spelled_out_agency_matches_acronym_in_source(ex, claim):
    src = S(article=ex["epa_source"])
    r = verify(claim, "supported", [Quote("article", ex["epa_source"])], src)
    assert "entity_missing" not in codes(r), r.failures
    assert {c["via"] for c in r.checked_entities if c["text"] in ("U.S", "Environmental", "Protection")} == {"equivalence"}
    r_off = verify(claim, "supported", [Quote("article", ex["epa_source"])], src, acronyms=False)
    assert "entity_missing" in codes(r_off)


def test_demonym_table(ex):
    # 53: source "Briton", claim "British"
    src = S(article=ex["jutting_source"])
    q = [Quote("article", ex["jutting_source"])]
    assert verify("Rurik Jutting is a 29-year-old British banker charged with murder.", "supported", q, src).verdict == "supported"
    r = verify("Rurik Jutting is a 29-year-old French banker charged with murder.", "supported", q, src)  # mutation
    assert r.verdict == "unsupported"


def test_two_letter_initials_never_match_a_name(ex):
    src = S(d="Shares rose after GG reported results on Friday afternoon.")   # mutation
    r = verify("Gordon Getty reported results on Friday.", "supported", [Quote("d", src["d"].text)], src)
    assert r.verdict == "unsupported"


# 7. atomic claims: span shape ----------------------------------------------------------------------

def test_claim_may_carry_two_spans_and_coverage_uses_both():
    a = "The mayor, who took office in 2019, resigned on Monday."
    spans = [(0, 9), (a.index("resigned"), len(a) - 1)]
    claims, _ = split(a, _Recorded([{"claim": "The mayor resigned on Monday.", "checkable": True,
                                    "answer_spans": ["The mayor", "resigned on Monday"]}]), "split-v4")
    assert claims[0].spans == spans
    assert [a[x:y] for x, y in uncovered(a, claims[0].spans)] == ["who took office in 2019"]


def test_sentences_keep_initials_and_closing_quotes_together():
    t = 'Police in the U.S. Virgin Islands said "no." Then they left.'
    assert [t[a:b] for a, b in sentences(t)] == ['Police in the U.S. Virgin Islands said "no."', "Then they left."]
