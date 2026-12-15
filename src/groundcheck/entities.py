"""Deterministic extraction of checkable entities: numbers, percents, currency, dates, proper nouns.

Each entity gets a canonical value so that equivalent forms compare equal:
  number     Decimal                 "3.5M" = "3.5 million" = "3,500,000"; "six" = "6"
  percent    Decimal                 "12%" = "12 percent" = "12 per cent"
  currency   (code, Decimal)         "$1.2m" = "$1.2 million" = "1.2 million dollars" = "US$1,200,000"
  date       (year, month, day)      parts may be None: "April 15, 1912" = "15 April 1912" = "1912-04-15";
                                     "February 7" = (None, 2, 7); "1912" = (1912, None, None)
  decade     int                     "1950s" = 1950
  proper     casefolded token        "Getty", "Xinhua", "COVID-19" (one entity per capitalized token)

Rules chosen to be strict rather than clever (a missed equivalence makes a claim unsupported, never
supported):
  - no rounding: "about 3.5M" and 3,512,000 are different numbers
  - "m"/"bn"/"k" suffixes scale only when attached to the number ("$600m", "200m"); "200 m" is 200
  - number words: two..twenty, thirty..ninety, hundred, thousand, dozen. "one" is excluded because
    it is mostly a pronoun ("one of", "no one"); "1" is still a number
  - a bare 4-digit number 1000-2099 with no comma is a year (a date); it also matches the number
  - any decimal digits (0-9 and other Unicode Nd digits) not claimed by a rule above become a number
    entity, so no digit goes unchecked; superscripts in units ("cm³") are not quantities and are skipped
  - proper nouns: capitalized tokens or acronyms, except single letters and common English words
    (COMMON), which are capitalized mostly because they start a sentence. Weekday names are common
    words (not required). Month names are dates, not proper nouns: "in April" = (None, 4, None) and
    is checked as a date; "May" alone is not, because it is also a verb
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from .normalize import norm

SCALE = {"thousand": 10**3, "k": 10**3, "million": 10**6, "mn": 10**6, "m": 10**6,
         "billion": 10**9, "bn": 10**9, "b": 10**9, "trillion": 10**12, "tn": 10**12}
WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
         "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
         "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30,
         "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
         "hundred": 100, "thousand": 1000, "dozen": 12}
MONTHS = {m: i for i, ms in enumerate([
    ("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
    ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"),
    ("october", "oct"), ("november", "nov"), ("december", "dec")], 1) for m in ms}
CUR_SYMBOL = {"$": "USD", "us$": "USD", "usd": "USD", "€": "EUR", "eur": "EUR", "£": "GBP",
              "gbp": "GBP", "¥": "JPY", "jpy": "JPY", "a$": "AUD", "aud": "AUD", "c$": "CAD",
              "cad": "CAD", "₹": "INR", "inr": "INR"}
CUR_WORD = {"dollar": "USD", "dollars": "USD", "euro": "EUR", "euros": "EUR", "yen": "JPY",
            "rupee": "INR", "rupees": "INR"}

# Common words that are capitalized only because they start a sentence or a title.
COMMON = set("""a an the this that these those there here it its it's he she they we you i his her
their our your my me him them us who whom whose which what when where why how if then than and or
but nor so yet for of in on at by to from with without within into onto over under after before
during since until while about above below between among through across against along around as
also both each every either neither some any all most many much more less few several such other
another no not only just even still already again once however therefore thus meanwhile moreover
furthermore although though because unless whether despite according overall additionally finally
first second third last next new old recent recently currently previously later earlier today
yesterday tomorrow now then according based is are was were be been being has have had do does did
can could will would shall should may might must not yes one two three four five six seven eight
nine ten many several local officials police authorities researchers scientists experts residents
people students users customers report reports study studies data analysis results result article
summary passage text source sources answer response question overall in-addition some
monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur thurs fri sat sun
instead indeed likewise similarly nevertheless nonetheless consequently hence accordingly besides
otherwise rather perhaps maybe certainly clearly notably specifically generally typically usually
often sometimes always never once twice following given including regarding concerning amid
among upon via per""".split())

_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+"
_SCALE_WORD = r"thousand|million|billion|trillion|mn|bn|tn"
_SYM = r"US\$|A\$|C\$|\$|€|£|¥|₹"
_CODE = r"USD|EUR|GBP|JPY|AUD|CAD|INR"


@dataclass(frozen=True)
class Entity:
    kind: str
    text: str
    start: int
    end: int
    value: object = field(compare=False)


def _dec(s: str) -> Decimal:
    try:
        return Decimal(s.replace(",", ""))
    except InvalidOperation:
        raise ValueError(s)


def _scaled(num: str, scale: str | None) -> Decimal:
    v = _dec(num)
    if scale:
        v *= SCALE[scale.lower().rstrip(".")]
    return v.normalize()


PATTERNS: list[tuple[str, re.Pattern]] = [
    ("currency", re.compile(
        rf"(?<![\w$])(?P<sym>{_SYM}|(?:{_CODE})\s?)(?P<num>{_NUM})(?:(?P<att>bn|mn|tn|m|k|b)\b|\s?(?P<sc>{_SCALE_WORD})\b)?",
        re.I)),
    ("currency", re.compile(
        rf"(?<![\w.,])(?P<num>{_NUM})(?:(?P<att>bn|mn|tn|m|k)\b|\s(?P<sc>{_SCALE_WORD}))?\s(?P<word>dollars?|euros?|yen|rupees?)\b",
        re.I)),
    ("percent", re.compile(rf"(?<![\w.,])(?P<num>{_NUM})\s?(?:%|per\s?cent\b|percentage points?\b)", re.I)),
    ("date", re.compile(r"(?<!\d)(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})(?!\d)")),
    ("date", re.compile(
        r"\b(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
        r"\s(?P<d>\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s(?P<y>\d{4})\b)?")),
    ("date", re.compile(
        r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?\s(?:of\s)?(?P<mon>Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b\.?(?:,?\s(?P<y>\d{4})\b)?")),
    ("date", re.compile(
        r"\b(?P<mon>January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.?,?\s(?P<y>\d{4})\b")),
    ("date", re.compile(r"\b(?P<mon>January|February|March|April|June|July|August|September|October|November|December)\b")),
    ("decade", re.compile(r"(?<![\w'])(?P<y>1\d|20)(?P<dd>\d0)'?s\b")),
    ("date", re.compile(r"(?<![\w$.,-])(?P<y>1\d{3}|20\d{2})(?![\w%,.]\d|\d|%)")),
    ("number", re.compile(
        rf"(?<![\w$.,-])(?P<num>{_NUM})(?:(?P<att>bn|mn|tn|m|k)\b|\s(?P<sc>{_SCALE_WORD})\b|(?:st|nd|rd|th)\b)?(?![\w%])(?![.,]\d)",
        re.I)),
    ("number", re.compile(rf"\b(?P<w>{'|'.join(sorted(WORDS, key=len, reverse=True))})\b(?:\s(?P<sc>{_SCALE_WORD})\b)?", re.I)),
]

PROPER = re.compile(r"(?<![\w'’-])(?:[A-Z][\w'’.&-]*[\w]|[A-Z])(?![\w])")


def _value(kind: str, m: re.Match):
    g = m.groupdict()
    if kind == "currency":
        if g.get("word"):
            code = CUR_WORD[g["word"].lower()]
        else:
            code = CUR_SYMBOL[g["sym"].strip().lower()]
        return (code, _scaled(g["num"], g.get("att") or g.get("sc")))
    if kind == "percent":
        return _dec(g["num"]).normalize()
    if kind == "date":
        y = int(g["y"]) if g.get("y") else None
        mo = g.get("mon") or g.get("m")
        if mo is not None:
            mo = int(mo) if mo.isdigit() else MONTHS[mo.lower().rstrip(".")]
        d = int(g["d"]) if g.get("d") else None
        if (mo is not None and not 1 <= mo <= 12) or (d is not None and not 1 <= d <= 31):
            return None
        return (y, mo, d)
    if kind == "decade":
        return int(g["y"] + g["dd"])
    if kind == "number":
        if g.get("w"):
            v = Decimal(WORDS[g["w"].lower()])
            if g.get("sc"):
                v *= SCALE[g["sc"].lower()]
            return v.normalize()
        return _scaled(g["num"], g.get("att") or g.get("sc"))
    raise ValueError(kind)


def extract(text: str) -> list[Entity]:
    """All entities in text, non-overlapping; earlier patterns win (currency > percent > date > number)."""
    taken: list[tuple[int, int]] = []
    out: list[Entity] = []

    def free(a: int, b: int) -> bool:
        return all(b <= x or a >= y for x, y in taken)

    for kind, pat in PATTERNS:
        for m in pat.finditer(text):
            a, b = m.span()
            if not free(a, b):
                continue
            v = _value(kind, m)
            if v is None:
                continue
            taken.append((a, b))
            out.append(Entity(kind, m.group(0), a, b, v))
    for m in PROPER.finditer(text):
        a, b = m.span()
        if not free(a, b):
            continue
        tok = m.group(0).rstrip(".")
        low = re.sub(r"'s$", "", norm(tok))
        if len(tok) == 1 or low in COMMON or re.sub(r"'s$", "", tok.casefold()) in COMMON:
            continue
        taken.append((a, a + len(tok)))
        out.append(Entity("proper", tok, a, a + len(tok), low))
    # Safety net: digits no rule above claimed still count as numbers ("60s", "No.7"), so a
    # claim's digits are never silently left unchecked.
    runs = []
    for m in re.finditer(r"\d+(?:[.,]\d+)*", text):
        if free(*m.span()):
            runs.append(m)
        else:  # partly claimed: check each leftover digit run on its own
            runs += [d for d in re.finditer(r"\d+", text[:m.end()]) if d.start() >= m.start() and free(*d.span())]
    for m in runs:
        a, b = m.span()
        if free(a, b):
            taken.append((a, b))
            raw = m.group(0).rstrip(".,")
            try:
                val = _dec(raw).normalize()
            except ValueError:  # "2.9.14", "1.2.3": not one number; must appear character for character
                val = raw
            out.append(Entity("number", m.group(0), a, b, val))
    return sorted(out, key=lambda e: e.start)


def _num_values(e: Entity) -> set:
    """Numeric values an entity can stand for when a claim gives a bare number."""
    if e.kind in ("number", "percent"):
        return {e.value}
    if e.kind == "currency":
        return {e.value[1]}
    if e.kind == "date" and e.value[1] is None and e.value[2] is None:
        return {Decimal(e.value[0])}
    return set()


def matches(claim_e: Entity, span_entities: list[Entity], span_text_norm: str) -> bool:
    """Is the claim entity present, in an equivalent form, among the span's entities?"""
    k, v = claim_e.kind, claim_e.value
    if k == "proper":
        toks = set()
        for t in re.findall(r"[\w&.'-]+", span_text_norm):
            for x in (t, t.strip(".'-")):
                toks.add(x)
                toks.add(re.sub(r"'s$", "", x))
        return v in toks
    for s in span_entities:
        if k == "number" and v in _num_values(s):
            return True
        if k == s.kind == "percent" and v == s.value:
            return True
        if k == s.kind == "currency" and v == s.value:
            return True
        if k == "date" and s.kind == "date":
            if all(c is None or c == sv for c, sv in zip(v, s.value)):
                return True
        if k == "date" and v[1] is None and v[2] is None and s.kind == "number" and s.value == Decimal(v[0]):
            return True
        if k == s.kind == "decade" and v == s.value:
            return True
    return False


# --- name equivalence: acronyms and demonyms -------------------------------------------------------
# A multi-word capitalized name matches its initials ("Environmental Protection Agency" = "EPA"),
# with a leading country prefix optional ("U.S. Environmental Protection Agency" = "EPA" or "USEPA"),
# and lowercase connectors skipped ("Institute for Health Metrics and Evaluation" = "IHME").
# The reverse holds too: an acronym in the claim matches a spelled-out name in the evidence.
# Only acronyms of 3+ letters written in capitals count; "Gordon Getty" never matches "GG".
CONNECTORS = {"of", "and", "for", "the", "&", "on", "de", "du", "la"}
COUNTRY_PREFIX = {"us", "u.s", "uk", "u.k", "un", "u.n", "eu", "e.u"}
# The only demonym equivalences used. Each line is one group; any member matches any other.
DEMONYMS = [
    {"britain", "british", "briton", "britons"},
    {"america", "american", "americans"},
    {"australia", "australian", "australians"},
    {"china", "chinese"},
    {"france", "french"},
    {"germany", "german", "germans"},
    {"indonesia", "indonesian", "indonesians"},
    {"israel", "israeli", "israelis"},
    {"japan", "japanese"},
    {"spain", "spanish"},
]
_TOKEN = re.compile(r"[A-Za-z][\w.'’&-]*")


def _key(tok: str) -> str:
    return re.sub(r"['’]s$", "", tok).strip(".").casefold()


def name_runs(text: str) -> list[tuple[int, int, list[str]]]:
    """Runs of 2+ capitalized words, connectors allowed inside: [(start, end, capitalized words)]."""
    runs, cur, pend = [], [], []
    for m in _TOKEN.finditer(text):
        w = m.group(0)
        last = (pend or cur)[-1] if cur else None
        gap = text[last.end():m.start()] if last else ""
        if cur and (len(gap) > 1 or (gap and not gap.isspace())):  # punctuation between: run ends
            runs.append(cur); cur, pend = [], []
        if w[0].isupper():
            cur += pend + [m]; pend = []
        elif cur and w.casefold() in CONNECTORS:
            pend.append(m)
        else:
            runs.append(cur); cur, pend = [], []
    runs.append(cur)
    out = []
    for r in runs:
        while r and _key(r[0].group(0)) in COMMON:  # sentence-initial "The", "However", ...
            r = r[1:]
        while r and not r[0].group(0)[0].isupper():
            r = r[1:]
        caps = [m for m in r if m.group(0)[0].isupper()]
        if len(caps) >= 2:
            out.append((r[0].start(), r[-1].end(), [m.group(0) for m in caps]))
    return out


ACRONYM = re.compile(r"[A-Z](?:\.?[A-Z]){2,5}s?")   # 3 to 6 capitals, dots allowed: EPA, U.S.A., NGOs
MIN_ACRONYM = 3   # 2-letter initials ("GG", "AG", "UN") are too ambiguous to equate with a name


def initials(words: list[str]) -> set[str]:
    out = {"".join(_key(w)[0] for w in words)}
    if _key(words[0]) in COUNTRY_PREFIX and len(words) >= 3:
        out.add("".join(_key(w)[0] for w in words[1:]))
        out.add(_key(words[0]).replace(".", "") + "".join(_key(w)[0] for w in words[1:]))
    return {x for x in out if len(x) >= MIN_ACRONYM}


def equivalent_names(claim: str, claim_entities: list[Entity], evidence_text: str) -> set[int]:
    """Indexes (into claim_entities) of proper nouns found in the evidence through an acronym or a
    demonym-table equivalence."""
    ev_tokens = {_key(m.group(0)).replace(".", "") for m in _TOKEN.finditer(evidence_text)}
    ev_acronyms = {_key(m.group(0)).replace(".", "").rstrip("s") for m in _TOKEN.finditer(evidence_text)
                   if ACRONYM.fullmatch(m.group(0).rstrip("."))}
    ev_initials = {x for _, _, w in name_runs(evidence_text) for x in initials(w)}
    found = set()
    for a, b, words in name_runs(claim):
        if initials(words) & ev_acronyms:
            found |= {i for i, e in enumerate(claim_entities) if e.kind == "proper" and a <= e.start < b}
    for i, e in enumerate(claim_entities):
        if e.kind != "proper":
            continue
        t = e.text.rstrip(".")
        if ACRONYM.fullmatch(t) and _key(t).replace(".", "").rstrip("s") in ev_initials:
            found.add(i)
        for g in DEMONYMS:
            if _key(t) in g and g & ev_tokens:
                found.add(i)
    return found
