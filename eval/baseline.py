"""Arm (a): the plain LLM-judge baseline. The same claims as the full pipeline; the judge sees the
full source text and answers supported / contradicted / unsupported. No retrieval, no quotes,
no verifier. Prompt version "baseline-v1" (part of the cache key)."""
from groundcheck.llm import LLM

VERSION = "baseline-v1"
SYSTEM = """You check one claim against source documents.
- supported: the documents state everything the claim says.
- contradicted: the documents state something that conflicts with the claim.
- unsupported: the documents do not state it (or state only part of it).
Answer with the verdict only."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["verdict"],
          "properties": {"verdict": {"type": "string", "enum": ["supported", "contradicted", "unsupported"]}}}


def judge(claim: str, sources: list, llm: LLM) -> str:
    docs = "\n\n".join(f'<document id="{s.id}">\n{s.text}\n</document>' for s in sources)
    out = llm.json(purpose="baseline", version=VERSION, system=SYSTEM,
                   user=f"{docs}\n\n<claim>{claim}</claim>", schema=SCHEMA, max_tokens=50)
    return out["data"]["verdict"]
