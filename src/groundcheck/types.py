"""Data types shared by the verifier and the pipeline. No LLM dependencies."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

VERDICTS = ("supported", "unsupported", "contradicted", "not_checkable")   # what the judge may propose
# Final verdicts add "unverified": the judge said supported, the quotes exist and every number, date
# and amount matches, but a soft check failed (a name not matched in the quotes, an anchor outside
# the window, an unresolved pronoun). Never counted as supported.
FINAL_VERDICTS = VERDICTS + ("unverified",)
SOFT_FAILURES = frozenset({"name_missing", "anchor_too_far", "unresolved_reference"})
# Every other failure code is hard: the claim is "unsupported".


@dataclass
class Source:
    id: str
    text: str


@dataclass
class Quote:
    """Evidence the judge proposes: text it claims appears verbatim in source `doc_id`."""
    doc_id: str
    text: str


@dataclass
class Evidence:
    """A proposed quote that the verifier located. Offsets index the original source text."""
    doc_id: str
    start: int
    end: int
    text: str          # source text at [start, end), exactly as in the source
    occurrences: int   # how many places the normalized quote matches (first one is reported)


@dataclass
class Failure:
    code: str          # invalid_verdict | not_checkable_not_allowed | no_quotes | unknown_doc |
                       # quote_too_short | quote_not_found | quote_wrong_doc | evidence_too_short |
                       # evidence_off_topic | unresolved_reference | entity_missing (number, date,
                       # percent, currency) | name_missing (proper noun) | anchor_not_found |
                       # anchor_too_far | judge_missing_parts. SOFT_FAILURES are soft, the rest hard.
    message: str


@dataclass
class VerifyResult:
    verdict: str                     # final verdict, after verification
    proposed_verdict: str            # what the judge said
    evidence: list[Evidence] = field(default_factory=list)
    anchors: list[Evidence] = field(default_factory=list)
    failures: list[Failure] = field(default_factory=list)
    checked_entities: list[dict] = field(default_factory=list)  # [{kind, text, found}]

    @property
    def passed(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict:
        return asdict(self)
