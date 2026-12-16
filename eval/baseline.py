"""Arm (a): the plain LLM-judge baseline. The same claims as the full pipeline; the judge sees the
full source text and answers supported / contradicted / unsupported. No retrieval, no quotes,
no verifier. Prompt versions (part of the cache key): baseline-v1 verdict only; baseline-v2 adds
the same 1-5 confidence field, with the same wording, as judge-v5."""
from groundcheck.judge import CONFIDENCE
from groundcheck.llm import LLM

VERSION = "baseline-v2"
SYSTEM = """You check one claim against source documents.
- supported: the documents state everything the claim says.
- contradicted: the documents state something that conflicts with the claim.
- unsupported: the documents do not state it (or state only part of it).
Answer with the verdict, then confidence.
- """ + CONFIDENCE
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["verdict", "confidence"],
          "properties": {"verdict": {"type": "string", "enum": ["supported", "contradicted", "unsupported"]},
                         "confidence": {"type": "integer", "enum": [1, 2, 3, 4, 5]}}}


def judge(claim: str, sources: list, llm: LLM) -> dict:
    docs = "\n\n".join(f'<document id="{s.id}">\n{s.text}\n</document>' for s in sources)
    out = llm.json(purpose="baseline", version=VERSION, system=SYSTEM,
                   user=f"{docs}\n\n<claim>{claim}</claim>", schema=SCHEMA, max_tokens=50)
    return out["data"]
