"""Split an answer into atomic, decontextualized claims, each traced to verbatim span(s) of the answer.

Prompt versions (the version is part of the LLM cache key):
  split-v1  Milestone 2 prompt.
  split-v2  v1 + not_checkable limited to greetings, meta-statements and the author's own opinions;
            reported statements ("X said Y") are checkable.
  split-v3  v2 + pronouns replaced only with the answer's own words, no acronym expansion, no added
            context; claims with different subjects/predicates split; 1-2 minimal answer spans.
  split-v4  v3 + an explicit compound-subject rule and example ("A and B did X" -> two claims);
            on dev-tune v3 still kept compound subjects together.

Deterministic additions (split-v2+): a claim marked not checkable that reports what someone said is
made checkable (REPORTED); claims that name something the answer never names are logged
(added_names). Coverage: answer text no claim span covers can be re-split once; what remains is
returned as "unchecked".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .entities import extract
from .llm import LLM
from .normalize import norm
from .sentences import sentences
from .verify import STOPWORDS, locate

_BASE = """You split an answer into claims for fact-checking against sources.

Rules:
- One claim per atomic factual statement. A sentence with two facts becomes two claims.
- Each claim must stand alone: replace pronouns and vague references (he, she, it, they, his, her, its, their, this, the company) with the name or noun phrase the answer itself uses for them. Use only words from the answer; never add facts, names or numbers that are not in the answer.
- Keep every number, date, amount and name exactly as the answer writes them.
- answer_span: copy, character for character, the shortest contiguous part of the answer that states the claim (usually a sentence or clause). It must appear verbatim in the answer.
{checkable}
- Cover every factual statement in the answer."""

_CHECKABLE_V1 = """- checkable: false only for statements that cannot be checked against sources at all: opinions, advice, greetings, statements about the answer itself ("Here is a summary"). Everything factual is checkable, even if you doubt the sources cover it."""

_CHECKABLE_V2 = """- checkable: false only for (a) greetings and sign-offs ("I hope that helps!"), (b) statements about the answer itself ("Here is a summary", "based on the given passages"), (c) the answer author's own hedges or opinions that say nothing about the sources. Everything else is checkable, including advice or instructions the sources give. Reported statements are always checkable: "X said Y", "the attorney stated that ...", "according to the report ..." claim that the source reports that statement."""

_V3 = """You split an answer into claims for fact-checking against sources.

Rules:
- One claim per atomic factual statement. Split statements with different subjects or different predicates joined by "and", "while", "as", "but" or "whereas" into separate claims: "A father is recovering while his sons remain critical" becomes "A father is recovering" and "The father's sons remain critical".
- Each claim must stand alone, but change as little as possible:
  - Replace a pronoun (he, she, it, they, his, her, its, their, him, them) only with the words the answer itself uses for that person or thing elsewhere ("It is banned" -> "The pesticide is banned" if the answer calls it "the pesticide").
  - Never expand acronyms or abbreviations (keep "EPA" as "EPA").
  - Never add context, places, product names or qualifiers that are not in that sentence of the answer. For "Click Options in the menu", write "Click Options in the menu", not "In Outlook, click Options in the menu".
- Keep every number, date, amount and name exactly as the answer writes them. Never add facts, names or numbers that are not in the answer.
- answer_spans: one or two minimal excerpts of the answer that state this claim, each copied character for character. Use the shortest excerpt that states the fact (a clause, not the whole sentence, when the sentence holds several facts). Use two excerpts only when the claim's words are separated by other text in the answer.
""" + _CHECKABLE_V2 + """
- Cover every factual statement in the answer."""

_V4 = _V3.replace(
    "\n- Each claim must stand alone, but change as little as possible:",
    """\n- A compound subject is several subjects: "The mayor and two council members resigned" becomes "The mayor resigned" and "Two council members resigned". Split it even when the predicate is the same, because each subject can be true or false on its own.
- Each claim must stand alone, but change as little as possible:""")

PROMPTS = {
    "split-v1": _BASE.format(checkable=_CHECKABLE_V1),
    "split-v2": _BASE.format(checkable=_CHECKABLE_V2),
    "split-v3": _V3,
    "split-v4": _V4,
}

_ITEM = {"claim": {"type": "string"}, "checkable": {"type": "boolean"}}
_SPAN_ONE = {"answer_span": {"type": "string"}}
_SPAN_MANY = {"answer_spans": {"type": "array", "items": {"type": "string"}}}


def _schema(version: str) -> dict:
    props = {**_ITEM, **(_SPAN_MANY if version in ("split-v3", "split-v4") else _SPAN_ONE)}
    return {"type": "object", "additionalProperties": False, "required": ["claims"],
            "properties": {"claims": {"type": "array", "items": {
                "type": "object", "properties": props, "required": list(props), "additionalProperties": False}}}}


REPORTED = re.compile(r"\b(?:said|says|stated|states|told|tells|according to|reported|reports|announced|"
                      r"claimed|claims|confirmed|added|explained|wrote|testified|alleged|warned)\b", re.I)
MAX_SPANS = 2


@dataclass
class Claim:
    text: str
    spans: list[tuple[int, int]]
    checkable: bool
    added_names: list[str] = field(default_factory=list)
    forced_checkable: bool = False
    resplit: bool = False
    compound_resplit: bool = False


def added_names(claim: str, answer: str) -> list[str]:
    """Proper nouns in the claim that the answer never uses (case-insensitive token match)."""
    toks = set()
    for t in re.findall(r"[\w&.'-]+", norm(answer)):
        for x in (t, t.strip(".'-")):
            toks |= {x, re.sub(r"'s$", "", x)}
    return [e.text for e in extract(claim) if e.kind == "proper" and e.value not in toks]


# Deterministic compound-subject check (after splitting). A claim whose text still has a compound
# subject -- "X and his/her/their/its Y <verb>", or a sentence starting "X and Y are/were/have/had" -- goes back to the splitter once with
# COMPOUND_INSTRUCTION. Cache/version key: "<split version>+compound-v1".
COMPOUND = re.compile(
    r"\band (?:his|her|their|its) (?:\w+ ){0,2}\w+ (?:are|were|is|was|have|has|had|became|will)\b"
    r"|^(?:the |a |an )?[\w'-]+(?: [\w'-]+){0,3} and (?:the |a |an )?[\w'-]+(?: [\w'-]+){0,3} (?:are|were|have|had)\b",
    re.IGNORECASE)
COMPOUND_VERSION = "compound-v2"   # v2 adds the pronoun rule (v1 left "Joe Langley was reunited with their ring")
COMPOUND_INSTRUCTION = (
    "The statement in <split_only> has a compound subject (several people or things joined by \"and\"). "
    "Write one claim per subject, each with the full predicate: \"A mother and her daughter were injured\" "
    "becomes \"A mother was injured\" and \"The mother's daughter was injured\". Keep each subject's own "
    "details with it, and use the same answer_spans rules as always.\n"
    "Each new claim has one subject, so a pronoun that meant the whole group (they, them, their) no longer fits. "
    "Replace it with the words the answer itself uses for the group, or with all the names: if the answer says "
    "\"the couple, Joe and Jenny Langley, who were reunited with their ring\", write \"Joe Langley was reunited "
    "with the couple's ring\", never \"Joe Langley was reunited with their ring\". Never add words the answer does not use.")
GROUP_PRONOUN = re.compile(r"\b(?:they|them|their|theirs|themselves)\b", re.IGNORECASE)


def has_group_pronoun(claim: str) -> bool:
    """Logged for compound-split claims: a plural pronoun left in a one-subject claim."""
    return bool(GROUP_PRONOUN.search(claim))


def has_compound_subject(claim: str) -> bool:
    return bool(COMPOUND.search(claim))


def _ask(answer: str, llm: LLM, version: str, only: list[str] | None, instruction: str = "",
         key_version: str = "") -> list[dict]:
    user = f"<answer>\n{answer}\n</answer>"
    purpose = "split"
    if only:
        joined = "\n".join(only)
        user += (f"\n\n<split_only>\n{joined}\n</split_only>\n\nSplit only the statements in <split_only>. "
                 "Use the rest of the answer only to resolve references.")
        purpose = "resplit"
    if instruction:
        user += "\n\n" + instruction
        purpose = "compound"
    out = llm.json(purpose=purpose, version=key_version or version, system=PROMPTS[version], user=user,
                   schema=_schema(version), max_tokens=4000)
    return out["data"]["claims"]


def split(answer: str, llm: LLM, version: str = "split-v1", only: list[str] | None = None,
          instruction: str = "", key_version: str = "") -> tuple[list[Claim], list[dict]]:
    """Returns (claims, dropped). A claim whose span is not found in the answer is dropped and
    reported, never checked silently."""
    claims, dropped = [], []
    for c in _ask(answer, llm, version, only, instruction, key_version):
        raw = c["answer_spans"][:MAX_SPANS] if "answer_spans" in c else [c["answer_span"]]
        spans = []
        for s in raw:
            ev = locate(s, answer) if re.search(r"\w", s) else None
            if ev is None:
                spans = None
                break
            spans.append((ev.start, ev.end))
        if not spans:
            dropped.append({"claim": c["claim"], "answer_spans": raw, "reason": "answer span not found in answer"})
            continue
        cl = Claim(c["claim"], sorted(spans), bool(c["checkable"]), resplit=bool(only))
        cl.added_names = added_names(cl.text, answer)   # logged for every version
        if version != "split-v1":
            if not cl.checkable and REPORTED.search(cl.text):
                cl.checkable, cl.forced_checkable = True, True
        claims.append(cl)
    return claims, dropped


# --- coverage -----------------------------------------------------------------------------------
_LIST_MARKER = re.compile(r"(?m)^[ \t]*(?:\d{1,3}[.)]|[-*•])[ \t]+")


# Uncovered text made only of these words carries no checkable fact ("and", "However,",
# "In summary, based on the given passages"): it is not reported as unchecked.
GLUE_WORDS = STOPWORDS | set("""although though whereas while sure yes okay ok summary conclusion based given
passage passages worth noting note notably importantly finally firstly secondly lastly instead hence
in on at overall additionally furthermore however moreover example instance next despite remember
important""".split())


def uncovered(answer: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Maximal runs of answer text outside every span that contain a letter or digit. Whitespace,
    punctuation, list markers ("1.", "-") and runs made only of GLUE_WORDS don't count."""
    covered = [False] * len(answer)
    for a, b in spans:
        for i in range(a, b):
            covered[i] = True
    for m in _LIST_MARKER.finditer(answer):
        for i in range(m.start(), m.end()):
            covered[i] = True
    out, i = [], 0
    while i < len(answer):
        if covered[i] or not answer[i].isalnum():
            i += 1
            continue
        j = i
        while j < len(answer) and not covered[j]:
            j += 1
        seg = answer[i:j]
        end = i + len(seg.rstrip())
        while end > i and not answer[end - 1].isalnum():
            end -= 1
        words = re.findall(r"[^\W_]+(?:'[^\W_]+)?", answer[i:end].casefold())
        if not all(w in GLUE_WORDS or w.replace("’", "'") in GLUE_WORDS for w in words):
            out.append((i, end))
        i = j
    return out


def uncovered_sentences(answer: str, regions: list[tuple[int, int]]) -> list[str]:
    sents = sentences(answer)
    return [answer[a:b] for a, b in sents if any(a < re_ and rs < b for rs, re_ in regions)]


def split_compounds(answer: str, claims: list[Claim], llm: LLM, version: str) -> tuple[list[Claim], int, list[dict]]:
    """Send each claim with a compound subject back to the splitter once. A claim is replaced only if
    the splitter returns 2+ claims for it. Returns (claims, number replaced, dropped)."""
    out, changed, dropped = [], 0, []
    for c in claims:
        if not (c.checkable and has_compound_subject(c.text)):
            out.append(c)
            continue
        span_text = " ... ".join(answer[a:b] for a, b in c.spans)
        new, d = split(answer, llm, version, only=[f"{span_text}  (claim: {c.text})"],
                       instruction=COMPOUND_INSTRUCTION, key_version=f"{version}+{COMPOUND_VERSION}")
        dropped += d
        if len(new) >= 2:
            changed += 1
            for n in new:
                n.compound_resplit = True
            out += new
        else:
            out.append(c)
    return out, changed, dropped
