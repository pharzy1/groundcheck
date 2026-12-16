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


# baseline-v3: the same judge, also asked to quote its evidence (for arm (d) and the evidence-
# integrity measurement). Quotes come first, then verdict, then confidence.
VERSION_QUOTING = "baseline-v3"
SYSTEM_QUOTING = """You check one claim against source documents.
- supported: the documents state everything the claim says.
- contradicted: the documents state something that conflicts with the claim.
- unsupported: the documents do not state it (or state only part of it).
quotes: for supported or contradicted, copy the sentences from the documents that show it, exactly as written, character for character, each with the id of its document. For unsupported, quotes may be empty.
Then give the verdict, then confidence.
- """ + CONFIDENCE
SCHEMA_QUOTING = {"type": "object", "additionalProperties": False, "required": ["quotes", "verdict", "confidence"],
                  "properties": {"quotes": {"type": "array", "items": {
                      "type": "object", "additionalProperties": False, "required": ["doc_id", "text"],
                      "properties": {"doc_id": {"type": "string"}, "text": {"type": "string"}}}},
                      "verdict": SCHEMA["properties"]["verdict"], "confidence": SCHEMA["properties"]["confidence"]}}


def judge_quoting(claim: str, sources: list, llm: LLM) -> dict:
    docs = "\n\n".join(f'<document id="{s.id}">\n{s.text}\n</document>' for s in sources)
    out = llm.json(purpose="baseline", version=VERSION_QUOTING, system=SYSTEM_QUOTING,
                   user=f"{docs}\n\n<claim>{claim}</claim>", schema=SCHEMA_QUOTING, max_tokens=1200)
    return out["data"]
