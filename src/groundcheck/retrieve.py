"""Passage chunking with character offsets, and BM25 retrieval of passages per claim."""
from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from .normalize import norm
from .types import Source

PASSAGE_WORDS = 80
OVERLAP_WORDS = 40
TOP_K = 4


@dataclass
class Passage:
    doc_id: str
    start: int
    end: int
    text: str


def chunk(source: Source, size: int = PASSAGE_WORDS, overlap: int = OVERLAP_WORDS) -> list[Passage]:
    words = list(re.finditer(r"\S+", source.text))
    if not words:
        return []
    out, step = [], max(1, size - overlap)
    for i in range(0, len(words), step):
        w = words[i:i + size]
        a, b = w[0].start(), w[-1].end()
        out.append(Passage(source.id, a, b, source.text[a:b]))
        if i + size >= len(words):
            break
    return out


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", norm(text))


class Retriever:
    def __init__(self, sources: list[Source]):
        self.passages = [p for s in sources for p in chunk(s)]
        self.bm25 = BM25Okapi([_tokens(p.text) for p in self.passages]) if self.passages else None

    def top(self, query: str, k: int = TOP_K) -> list[Passage]:
        if not self.passages:
            return []
        scores = self.bm25.get_scores(_tokens(query))
        order = sorted(range(len(self.passages)), key=lambda i: (-scores[i], i))
        return [self.passages[i] for i in order[:k]]
