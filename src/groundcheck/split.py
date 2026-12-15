"""Split an answer into atomic, decontextualized claims, each traced to a verbatim span of the answer."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .llm import LLM
from .verify import locate

PROMPT_VERSION = "split-v1"

SYSTEM = """You split an answer into claims for fact-checking against sources.

Rules:
- One claim per atomic factual statement. A sentence with two facts becomes two claims.
- Each claim must stand alone: replace pronouns and vague references (he, she, it, they, his, her, its, their, this, the company) with the name or noun phrase the answer itself uses for them. Use only words from the answer; never add facts, names or numbers that are not in the answer.
- Keep every number, date, amount and name exactly as the answer writes them.
- answer_span: copy, character for character, the shortest contiguous part of the answer that states the claim (usually a sentence or clause). It must appear verbatim in the answer.
- checkable: false only for statements that cannot be checked against sources at all: opinions, advice, greetings, statements about the answer itself ("Here is a summary"). Everything factual is checkable, even if you doubt the sources cover it.
- Cover every factual statement in the answer."""

SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "answer_span": {"type": "string"},
                    "checkable": {"type": "boolean"},
                },
                "required": ["claim", "answer_span", "checkable"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}


@dataclass
class Claim:
    text: str
    answer_start: int
    answer_end: int
    checkable: bool


def split(answer: str, llm: LLM) -> tuple[list[Claim], list[dict]]:
    """Returns (claims, dropped). A claim whose answer_span is not found in the answer is dropped
    and reported, never checked silently."""
    out = llm.json(purpose="split", system=SYSTEM, user=f"<answer>\n{answer}\n</answer>",
                   schema=SCHEMA, max_tokens=4000)
    claims, dropped = [], []
    for c in out["data"]["claims"]:
        ev = locate(c["answer_span"], answer) if re.search(r"\w", c["answer_span"]) else None
        if ev is None:
            dropped.append({"claim": c["claim"], "answer_span": c["answer_span"], "reason": "answer_span not found in answer"})
            continue
        claims.append(Claim(c["claim"], ev.start, ev.end, bool(c["checkable"])))
    return claims, dropped
