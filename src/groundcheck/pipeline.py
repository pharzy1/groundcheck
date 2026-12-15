"""check(answer, sources) -> Report: split -> retrieve -> judge -> verify."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import judge as judge_mod
from . import split as split_mod
from .llm import DEFAULT_MODEL, LLM, Meter
from .normalize import normalize
from .retrieve import TOP_K, Retriever
from .types import Quote, Source, VerifyResult
from .verify import PRONOUN, verify


@dataclass
class ClaimResult:
    claim: str
    answer_start: int
    answer_end: int
    checkable: bool
    verdict: str
    judge_verdict: str
    reason: str
    evidence: list[dict]
    failures: list[dict]
    checked_entities: list[dict]
    passages: list[dict]


@dataclass
class Report:
    answer: str
    sources: list[dict]
    claims: list[ClaimResult]
    dropped_claims: list[dict]
    usage: dict
    config: dict
    counts: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _as_sources(sources) -> list[Source]:
    if isinstance(sources, dict):
        return [s if isinstance(s, Source) else Source(k, s) for k, s in sources.items()]
    return [s if isinstance(s, Source) else Source(f"doc{i}", s) for i, s in enumerate(sources)]


def check(answer: str, sources, *, model: str = DEFAULT_MODEL, max_cost: float = 1.00,
          verifier: bool = True, top_k: int = TOP_K, llm: LLM | None = None, run_label: str = "") -> Report:
    """Check every claim in `answer` against `sources` (list of Source/str, or {id: text}).
    verifier=False takes the judge's verdict as-is (evaluation arm (b) only)."""
    srcs = _as_sources(sources)
    by_id = {s.id: s for s in srcs}
    llm = llm or LLM(model=model, meter=Meter(max_cost=max_cost, run_label=run_label))
    normalized = {s.id: normalize(s.text) for s in srcs}
    retriever = Retriever(srcs)

    claims, dropped = split_mod.split(answer, llm)
    results = []
    for c in claims:
        passages = retriever.top(c.text, top_k) if c.checkable else []
        if c.checkable:
            j = judge_mod.judge(c.text, passages, llm)
        else:
            j = {"verdict": "not_checkable", "quotes": [], "reason": "marked not checkable by the splitter"}
        quotes = [Quote(q["doc_id"], q["text"]) for q in j["quotes"]]
        v: VerifyResult = verify(c.text, j["verdict"], quotes, by_id, checkable=c.checkable, _normalized=normalized)
        verdict = v.verdict if verifier else j["verdict"]
        results.append(ClaimResult(
            claim=c.text, answer_start=c.answer_start, answer_end=c.answer_end, checkable=c.checkable,
            verdict=verdict, judge_verdict=j["verdict"], reason=j["reason"],
            evidence=[asdict(e) for e in v.evidence], failures=[asdict(f) for f in v.failures],
            checked_entities=v.checked_entities,
            passages=[{"doc_id": p.doc_id, "start": p.start, "end": p.end} for p in passages]))

    counts = {v: sum(r.verdict == v for r in results) for v in ("supported", "contradicted", "unsupported", "not_checkable")}
    counts["claims"] = len(results)
    counts["dropped"] = len(dropped)
    counts["demoted_by_verifier"] = sum(r.judge_verdict != r.verdict for r in results)
    counts["claims_with_pronoun"] = sum(bool(PRONOUN.search(r.claim)) for r in results)
    counts["unresolved_reference"] = sum(any(f["code"] == "unresolved_reference" for f in r.failures) for r in results)
    return Report(answer=answer, sources=[{"id": s.id, "chars": len(s.text)} for s in srcs], claims=results,
                  dropped_claims=dropped, usage=llm.meter.summary(), counts=counts,
                  config={"model": llm.model, "verifier": verifier, "top_k": top_k,
                          "split_prompt": split_mod.PROMPT_VERSION, "judge_prompt": judge_mod.PROMPT_VERSION})
