"""Meaning-preserving text normalization with a map back to original character offsets.

Only these changes are made, and only to compare text (offsets always refer to the original):
  whitespace   every run of whitespace (incl. no-break and other Unicode spaces) -> one space;
               zero-width characters removed; leading/trailing space removed
  quotes       all single/double quote and apostrophe variants (' " ‘ ’ ‚ ‛ “ ” „ ‟ ′ ″ « » `) -> '
  dashes       hyphen and dash variants (‐ ‑ ‒ – — ― − ﹘ ﹣ －) -> -
  compat       Unicode NFKC per character (ligatures like "ﬁ" -> "fi", full-width forms, "…" -> "...")
  case         casefold
Nothing else: no stemming, no punctuation removal, no number rewriting.
"""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass

QUOTES = set("'\"‘’‚‛“”„‟′″«»`´")
DASHES = set("‐‑‒–—―−﹘﹣－")
ZERO_WIDTH = set("​‌‍⁠﻿­")


@dataclass(frozen=True)
class Normalized:
    text: str            # normalized text
    starts: list[int]    # starts[i] = original index of the character that produced text[i]
    ends: list[int]      # ends[i] = original index just after that character

    def span(self, i: int, j: int) -> tuple[int, int]:
        """Original (start, end) for normalized slice [i, j), j > i."""
        return self.starts[i], self.ends[j - 1]


def _char(c: str) -> str:
    if c in ZERO_WIDTH:
        return ""
    if c.isspace():
        return " "
    if c in QUOTES:
        return "'"
    if c in DASHES:
        return "-"
    out = unicodedata.normalize("NFKC", c)
    out = "".join("'" if x in QUOTES else "-" if x in DASHES else x for x in out)
    return out.casefold()


def normalize(text: str) -> Normalized:
    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for i, c in enumerate(text):
        rep = _char(c)
        for ch in rep:
            if ch == " " and (not out or out[-1] == " "):
                if out and out[-1] == " ":
                    ends[-1] = i + 1  # the space run now covers this char too
                continue
            out.append(ch)
            starts.append(i)
            ends.append(i + 1)
    while out and out[-1] == " ":
        out.pop(), starts.pop(), ends.pop()
    return Normalized("".join(out), starts, ends)


def norm(text: str) -> str:
    return normalize(text).text
