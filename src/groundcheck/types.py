"""Data types shared by the verifier and the pipeline. No LLM dependencies."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

VERDICTS = ("supported", "unsupported", "contradicted", "not_checkable")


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
    code: str          # quote_not_found | unknown_doc | quote_too_short | no_quotes | entity_missing |
                       # not_checkable_not_allowed | invalid_verdict
    message: str


@dataclass
class VerifyResult:
    verdict: str                     # final verdict, after verification
    proposed_verdict: str            # what the judge said
    evidence: list[Evidence] = field(default_factory=list)
    failures: list[Failure] = field(default_factory=list)
    checked_entities: list[dict] = field(default_factory=list)  # [{kind, text, found}]

    @property
    def passed(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict:
        return asdict(self)
