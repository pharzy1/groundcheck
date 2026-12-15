"""The judge: given a claim and retrieved passages, propose a verdict with verbatim quotes."""
from __future__ import annotations

from .llm import LLM
from .retrieve import Passage

PROMPT_VERSION = "judge-v1"

SYSTEM = """You check one claim against source passages. You may only use the passages.

Verdicts:
- supported: the passages state everything in the claim, including every name, number and date.
- contradicted: a passage states something that conflicts with the claim about the same subject.
- unsupported: the passages do not state the claim (missing, only partly stated, or too vague).
- not_checkable: never use this unless the claim is an opinion, advice or a statement about the answer itself.

Evidence:
- For supported or contradicted, give quotes: copy the exact words from the passages, character for character, with no ellipses, brackets, paraphrase or added words. Each quote must come from one passage; give its doc_id. Quote whole sentences or clauses that contain every name, number and date the verdict depends on. Use several quotes if the facts are in different places.
- For unsupported, quotes may be empty.
- reason: one short sentence."""

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["supported", "contradicted", "unsupported", "not_checkable"]},
        "quotes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"doc_id": {"type": "string"}, "text": {"type": "string"}},
                "required": ["doc_id", "text"],
                "additionalProperties": False,
            },
        },
        "reason": {"type": "string"},
    },
    "required": ["verdict", "quotes", "reason"],
    "additionalProperties": False,
}


def render(claim: str, passages: list[Passage]) -> str:
    ps = "\n".join(f'<passage doc_id="{p.doc_id}">\n{p.text}\n</passage>' for p in passages)
    return f"{ps}\n\n<claim>{claim}</claim>"


def judge(claim: str, passages: list[Passage], llm: LLM) -> dict:
    out = llm.json(purpose="judge", system=SYSTEM, user=render(claim, passages), schema=SCHEMA, max_tokens=1500)
    return out["data"]
