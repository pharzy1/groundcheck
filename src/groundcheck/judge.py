"""The judge: given a claim and retrieved passages, propose a verdict with verbatim quotes.

Prompt versions (part of the LLM cache key):
  judge-v1  Milestone 2 prompt.
  judge-v2  v1 + missing_parts (every part of the claim the quotes don't state; non-empty forces
            unsupported in code) + "not stated means unsupported, never supported with a caveat".
  judge-v3  v2 + anchors (a quote naming what an evidence quote calls "it"/"he"/a short form, from
            the same sentence or the 2 before) + quotes must be whole sentences or whole clauses +
            output order quotes, anchors, missing_parts, reason, verdict (verdict last, so it is
            decided after the gaps are listed; in v2 the judge often wrote "supported" first and a
            caveat after).
  judge-v4  v3, but never not_checkable: since split-v2 the splitter alone decides what is
            checkable, and advice/instructions found in the sources are checkable (v1-v3 let the
            judge call "advice" not_checkable, which the verifier then refused).
"""
from __future__ import annotations

from .llm import LLM
from .retrieve import Passage

_V1 = """You check one claim against source passages. You may only use the passages.

Verdicts:
- supported: the passages state everything in the claim, including every name, number and date.
- contradicted: a passage states something that conflicts with the claim about the same subject.
- unsupported: the passages do not state the claim (missing, only partly stated, or too vague).
- not_checkable: never use this unless the claim is an opinion, advice or a statement about the answer itself.

Evidence:
- For supported or contradicted, give quotes: copy the exact words from the passages, character for character, with no ellipses, brackets, paraphrase or added words. Each quote must come from one passage; give its doc_id. Quote whole sentences or clauses that contain every name, number and date the verdict depends on. Use several quotes if the facts are in different places.
- For unsupported, quotes may be empty.
- reason: one short sentence."""

_V2 = """You check one claim against source passages. You may only use the passages.

Verdicts:
- supported: your quotes state every part of the claim: every name, number, date, action, place, manner and qualifier. Words with the same meaning count as stated; inferences, assumptions and "implied" do not.
- contradicted: a passage states something that conflicts with the claim about the same subject.
- unsupported: anything else. If any part of the claim is not stated in your quotes, even one word such as a manner ("rushed"), a location ("in the toolbar") or a degree ("highly"), the verdict is unsupported. Never answer "supported" with a caveat.
- not_checkable: never use this unless the claim is an opinion, advice or a statement about the answer itself.

missing_parts: list every word or phrase of the claim that your quotes do not state. If the list is not empty, the verdict must be unsupported. For contradicted, leave it empty.

Evidence:
- For supported or contradicted, give quotes: copy the exact words from the passages, character for character, with no ellipses, brackets, paraphrase or added words. Each quote must come from one passage; give its doc_id. Quote whole sentences or clauses that contain every name, number and date the verdict depends on. Use several quotes if the facts are in different places.
- For unsupported, quotes may be empty.
- reason: one short sentence."""

_V3 = _V2.replace(
    "- For unsupported, quotes may be empty.",
    """- Each quote must be a whole sentence, or at least the whole clause the claim depends on. Never stop a quote in the middle of a clause.
- anchors: if a quote refers to a person or thing only by a pronoun or a short form ("It", "He", "the agency", a surname), add an anchor: an exact quote of the words that name it in full. The anchor must come from the same sentence as that quote or one of the two sentences just before it; anchors from anywhere else are rejected. Leave anchors empty when not needed.
- For unsupported, quotes may be empty.

Fill the fields in order: quotes, anchors, missing_parts, reason, and only then the verdict, which must follow from them.""")

_V4 = _V3.replace(
    "- not_checkable: never use this unless the claim is an opinion, advice or a statement about the answer itself.",
    "- not_checkable: do not use. Every claim you receive has already been judged checkable; instructions and advice are checked against what the passages say.")
assert _V4 != _V3
PROMPTS = {"judge-v1": _V1, "judge-v2": _V2, "judge-v3": _V3, "judge-v4": _V4}

_QUOTES = {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["doc_id", "text"],
                                      "properties": {"doc_id": {"type": "string"}, "text": {"type": "string"}}}}


_VERDICT = {"type": "string", "enum": ["supported", "contradicted", "unsupported", "not_checkable"]}
_LIST = {"type": "array", "items": {"type": "string"}}


def _schema(version: str) -> dict:
    if version in ("judge-v3", "judge-v4"):
        props = {"quotes": _QUOTES, "anchors": _QUOTES, "missing_parts": _LIST, "reason": {"type": "string"},
                 "verdict": _VERDICT}
    else:
        props = {"verdict": _VERDICT, "quotes": _QUOTES}
        if version == "judge-v2":  # v1 has no missing_parts
            props["missing_parts"] = _LIST
        props["reason"] = {"type": "string"}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def render(claim: str, passages: list[Passage]) -> str:
    ps = "\n".join(f'<passage doc_id="{p.doc_id}">\n{p.text}\n</passage>' for p in passages)
    return f"{ps}\n\n<claim>{claim}</claim>"


def judge(claim: str, passages: list[Passage], llm: LLM, version: str = "judge-v1") -> dict:
    out = llm.json(purpose="judge", version=version, system=PROMPTS[version], user=render(claim, passages),
                   schema=_schema(version), max_tokens=1500)["data"]
    out.setdefault("missing_parts", [])
    out.setdefault("anchors", [])
    return out
