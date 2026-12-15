"""Meaning-preserving text normalization with a map back to original character offsets.

Only these changes are made, and only to compare text (offsets always refer to the original):
  whitespace   every run of whitespace (incl. no-break and other Unicode spaces) -> one space;
               zero-width characters removed; leading/trailing space removed
  quotes       all single/double quote and apostrophe variants (' " ‘ ’ ‚ ‛ “ ” „ ‟ ′ ″ « » `) -> '
  dashes       hyphen and dash variants (‐ ‑ ‒ – — ― − ﹘ ﹣ －) -> -
  compat       Unicode NFKC per character (ligatures like "ﬁ" -> "fi", full-width forms, "…" -> "...")
  hyphens      a hyphen or dash directly between two letters is dropped, including one followed by
               a line break ("inter-\nnational" = "international"; "well-known" = "wellknown";
               "Bergen–Belsen" = "Bergen-Belsen"), on both sides, so line-break hyphenation in PDFs
               and hyphen/dash variants compare equal. Spaced dashes (" — ") become "-".
  case         casefold
Nothing else: no stemming, no punctuation removal, no number rewriting.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

QUOTES = set("'\"‘’‚‛“”„‟′″«»`´")
DASHES = set("‐‑‒–—―−﹘﹣－")
ZERO_WIDTH = set("\u200b\u200c\u200d\u2060\ufeff\u00ad")  # zero-width space/joiners, word joiner, BOM, soft hyphen
HYPHEN_BETWEEN_LETTERS = re.compile(
    r"(?<=[^\W\d_])[-\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d](?:[ \t]*\r?\n[ \t]*)?(?=[^\W\d_])")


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
    drop = set()
    for m in HYPHEN_BETWEEN_LETTERS.finditer(text):
        drop.update(range(m.start(), m.end()))
    for i, c in enumerate(text):
        rep = "" if i in drop else _char(c)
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
