"""Sentence spans with character offsets. Deterministic, no LLM. Used for coverage (answers) and the
anchor window (sources)."""
from __future__ import annotations

import re

# A boundary is sentence-final punctuation (with any closing quotes/brackets, which stay in the
# sentence) followed by whitespace, or a line break. No boundary after "U.S."-style initials, common
# titles ("Dr."), or a list number at the start of a line ("1.").
_BOUNDARY = re.compile(r"([.!?][\"'”’)\]]*)\s+(?=\S)|\n+")
_NO_SPLIT_AFTER = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|vs|No|Gov|Sen|Rep|Gen|Lt|Col)\.|\b[A-Z]\.(?:[A-Z]\.)*|^\s*\d{1,3}\.)$")


def sentences(text: str) -> list[tuple[int, int]]:
    """[(start, end)] of each sentence, trimmed of surrounding whitespace, covering all non-space text."""
    out, start = [], 0
    for m in _BOUNDARY.finditer(text):
        if m.group(1):
            end = m.end(1)
            if _NO_SPLIT_AFTER.search(text[start:end]):
                continue
        else:
            end = m.start()
        out.append((start, end))
        start = m.end()
    out.append((start, len(text)))
    res = []
    for a, b in out:
        seg = text[a:b]
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg) - len(seg.rstrip())
        if seg.strip():
            res.append((a + lead, b - trail))
    return res


def index_of(spans: list[tuple[int, int]], pos: int) -> int:
    """Index of the sentence containing character `pos` (or the nearest one before it)."""
    best = 0
    for i, (a, _) in enumerate(spans):
        if a <= pos:
            best = i
        else:
            break
    return best
