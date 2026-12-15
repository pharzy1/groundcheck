"""groundcheck: claim-by-claim groundedness checking.

The deterministic core (normalize, entities, verify, types) has no LLM dependencies and can be used
on its own: `from groundcheck.verify import verify`.
"""
from .types import Evidence, Failure, Quote, Source, VerifyResult
from .verify import locate, verify

__all__ = ["Evidence", "Failure", "Quote", "Source", "VerifyResult", "check", "locate", "verify"]


def check(answer, sources, **kwargs):
    """Split, retrieve, judge and verify. Imported lazily so the core never needs the LLM side."""
    from .pipeline import check as _check
    return _check(answer, sources, **kwargs)
