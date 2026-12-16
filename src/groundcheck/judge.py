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
  judge-v5  semantic judge: decides entailment; paraphrase and synonyms count as stated;
            missing_parts lists only missing facts (who/what/when/where/how much, causal links,
            meaning-changing qualifiers), never missing wording; anchors up to 4 sentences back;
            confidence 1-5 after the verdict. The verifier rules are unchanged, so code stays strict
            on quotes, numbers, dates and names. Sources are shown with character offsets; with
            the full-source path they are whole documents instead of BM25 passages.
  judge-q1  FINAL (2026-12-16). Plain full-source judge that also quotes its evidence: verdict,
            1-5 confidence, verbatim quotes. Same text as eval/baseline.py "baseline-v3", which was
            measured on dev as arm (d0). No rules prompt, no anchors, no missing_parts.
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
CONFIDENCE = "confidence: 1 to 5, how sure you are that the verdict is right (5 = certain, 3 = unsure, 1 = a guess)."

_V5 = f"""You decide whether the source text entails one claim. Use only the sources.

Verdicts:
- supported: the sources state every fact in the claim. Decide on meaning, not wording: paraphrases and synonyms count as stated ("has taken a lot of flak" states "has been widely criticized"; "five-year-old Dulce" states "Dulce is a young girl"). A fact that follows only by guessing or outside knowledge is not stated.
- contradicted: the sources state something that conflicts with a fact in the claim about the same subject.
- unsupported: at least one fact in the claim is not stated, not even in other words.
- not_checkable: do not use. Every claim you receive is checkable; instructions and advice are checked against what the sources say.

missing_parts: list only facts of the claim that the sources do not state: who, what, when, where, how much or how many, a causal link ("caused by", "because"), or a qualifier that changes the meaning ("critical" vs "improving", "all" vs "some", "planned" vs "done"). Never list a difference in wording. If the list is not empty, the verdict must be unsupported. For contradicted, leave it empty.

Evidence:
- For supported or contradicted, give quotes: copy the exact words from the sources, character for character, with no ellipses, brackets, paraphrase or added words. Each quote must come from one document; give its doc_id. Quote whole sentences, or at least the whole clause the verdict depends on, including every name, number and date it depends on. Use several quotes if the facts are in different places.
- anchors: if a quote refers to a person or thing only by a pronoun or a short form ("It", "He", "the agency", a surname), add an anchor: an exact quote of the words that name it in full, from the same sentence or one of the four sentences just before it. Leave anchors empty when not needed.
- For unsupported, quotes may be empty.
- reason: one short sentence.
- {CONFIDENCE}

Fill the fields in order: quotes, anchors, missing_parts, reason, verdict, and last confidence."""

_Q1 = """You check one claim against source documents.
- supported: the documents state everything the claim says.
- contradicted: the documents state something that conflicts with the claim.
- unsupported: the documents do not state it (or state only part of it).
quotes: for supported or contradicted, copy the sentences from the documents that show it, exactly as written, character for character, each with the id of its document. For unsupported, quotes may be empty.
Then give the verdict, then confidence.
- """ + CONFIDENCE

PROMPTS = {"judge-v1": _V1, "judge-v2": _V2, "judge-v3": _V3, "judge-v4": _V4, "judge-v5": _V5, "judge-q1": _Q1}

_QUOTES = {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["doc_id", "text"],
                                      "properties": {"doc_id": {"type": "string"}, "text": {"type": "string"}}}}


_VERDICT = {"type": "string", "enum": ["supported", "contradicted", "unsupported", "not_checkable"]}
_LIST = {"type": "array", "items": {"type": "string"}}


def _schema(version: str) -> dict:
    if version == "judge-q1":
        return {"type": "object", "additionalProperties": False, "required": ["quotes", "verdict", "confidence"],
                "properties": {"quotes": _QUOTES,
                               "verdict": {"type": "string", "enum": ["supported", "contradicted", "unsupported"]},
                               "confidence": {"type": "integer", "enum": [1, 2, 3, 4, 5]}}}
    if version in ("judge-v3", "judge-v4", "judge-v5"):
        props = {"quotes": _QUOTES, "anchors": _QUOTES, "missing_parts": _LIST, "reason": {"type": "string"},
                 "verdict": _VERDICT}
        if version == "judge-v5":
            props["confidence"] = {"type": "integer", "enum": [1, 2, 3, 4, 5]}
    else:
        props = {"verdict": _VERDICT, "quotes": _QUOTES}
        if version == "judge-v2":  # v1 has no missing_parts
            props["missing_parts"] = _LIST
        props["reason"] = {"type": "string"}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def render(claim: str, passages: list[Passage], version: str = "judge-v1", full: bool = False) -> str:
    if version == "judge-q1":   # whole documents (or BM25 passages over 30K tokens), with offsets for passages
        return "\n\n".join(f'<document id="{p.doc_id}">\n{p.text}\n</document>' if full else
                             f'<document id="{p.doc_id}" chars="{p.start}-{p.end}">\n{p.text}\n</document>'
                             for p in passages) + f"\n\n<claim>{claim}</claim>"
    if version in ("judge-v1", "judge-v2", "judge-v3", "judge-v4"):
        ps = "\n".join(f'<passage doc_id="{p.doc_id}">\n{p.text}\n</passage>' for p in passages)
    else:   # v5+: character offsets in the source document
        ps = "\n".join(f'<source doc_id="{p.doc_id}" chars="{p.start}-{p.end}">\n{p.text}\n</source>' for p in passages)
    return f"{ps}\n\n<claim>{claim}</claim>"


def judge(claim: str, passages: list[Passage], llm: LLM, version: str = "judge-v1", full: bool = False) -> dict:
    out = llm.json(purpose="judge", version=version, system=PROMPTS[version], user=render(claim, passages, version, full),
                   schema=_schema(version), max_tokens=1200 if version == "judge-q1" else 1500)["data"]
    out.setdefault("reason", "")
    out.setdefault("missing_parts", [])
    out.setdefault("anchors", [])
    out.setdefault("confidence", None)
    return out
