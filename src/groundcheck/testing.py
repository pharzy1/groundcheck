"""assert_grounded: fail a test when an answer isn't grounded in its sources.

    from groundcheck.testing import assert_grounded
    assert_grounded(answer, ["docs/"], min_rate=0.9, max_cost=0.10)

Same rules as the CLI: in CI (the CI environment variable is set) max_cost is required; max_cost=0
replays a committed cache (cache_dir) at $0 and fails on a cache miss instead of calling the API.
"""
from __future__ import annotations

import os
from pathlib import Path

from .pipeline import Config, check, grounded_rate
from .types import Source


def in_ci() -> bool:
    return os.environ.get("CI", "").strip().lower() not in ("", "0", "false", "no")


def _sources(sources):
    if isinstance(sources, (str, Path)):
        sources = [sources]
    if isinstance(sources, (list, tuple)) and sources and all(isinstance(s, (str, Path)) and Path(s).exists() for s in sources):
        from .sources import load_sources
        return load_sources(list(sources))
    return sources


class GroundingError(AssertionError):
    def __init__(self, message: str, report: dict):
        super().__init__(message)
        self.report = report


def assert_grounded(answer: str, sources, min_rate: float = 1.0, *, max_cost: float | None = None,
                    cache_dir: str | Path | None = None, min_confidence: int = 1, html: str | Path | None = None,
                    llm=None) -> dict:
    """Check `answer` against `sources` (paths to files/directories, Source objects, strings, or
    {id: text}). Raises GroundingError (an AssertionError) if the share of checkable claims that are
    supported is below `min_rate`; answers with no checkable claim pass. Returns the report dict.
    `html`: also write the HTML report there (its path is in the failure message)."""
    __tracebackhide__ = True   # pytest: show the failure message, not this function
    if not 0 <= min_rate <= 1:
        raise ValueError("min_rate must be between 0 and 1")
    if max_cost is None:
        if in_ci() and llm is None:
            raise ValueError("max_cost is required in CI (use 0 to replay a committed cache at $0)")
        max_cost = 1.00
    srcs = _sources(sources)
    if llm is None:
        from .llm import LLM, Meter
        llm = LLM(meter=Meter(max_cost=max_cost, run_label="pytest"), cache_dir=cache_dir)
    report = check(answer, srcs, config=Config(min_confidence=min_confidence), llm=llm).to_dict()
    if html:
        from .report_html import render
        src_objs = srcs if isinstance(srcs, list) and srcs and isinstance(srcs[0], Source) else \
            [Source(k, v) for k, v in (srcs.items() if isinstance(srcs, dict) else
                                       ((f"doc{i + 1}", s) if isinstance(s, str) else (s.id, s.text) for i, s in enumerate(srcs)))]
        Path(html).parent.mkdir(parents=True, exist_ok=True)
        Path(html).write_text(render(report, src_objs), encoding="utf-8")
    rate = grounded_rate(report)
    if rate is not None and rate < min_rate:
        bad = [c for c in report["claims"] if c["verdict"] in ("unsupported", "contradicted")]
        lines = [f"grounded rate {rate:.2f} < {min_rate:.2f}: {len(bad)} of "
                 f"{sum(c['verdict'] != 'not_checkable' for c in report['claims'])} checkable claims not supported"]
        lines += [f"  [{c['verdict']}] {c['claim']}" for c in bad]
        if html:
            lines.append(f"HTML report: {html}")
        raise GroundingError("\n".join(lines), report)
    return report
