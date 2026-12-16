"""check(answer, sources) -> Report: split -> (coverage re-split) -> retrieve -> judge -> verify."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from . import judge as judge_mod
from . import split as split_mod
from .llm import DEFAULT_MODEL, LLM, Meter
from .normalize import normalize
from .retrieve import TOP_K, Passage, Retriever
from .types import Quote, Source, VerifyResult
from .verify import PRONOUN, verify


@dataclass(frozen=True)
class Config:
    split_prompt: str = "split-v4"
    judge_prompt: str = "judge-v5"
    coverage: bool = True       # re-split uncovered sentences once; report the rest as unchecked
    acronyms: bool = True       # acronym/demonym name equivalence in the verifier
    verifier: bool = True       # False = take the judge's verdict as-is (evaluation arm (b) only)
    top_k: int = TOP_K
    anchor_window: int | str = 4               # sentences before the quote, or "paragraph"; chosen on
                                               # merged dev 2026-12-15 (results/dev/grid.json)
    surname_rule: bool = True                  # soft-check relief for surname-only quotes
    compound_resplit: bool = True              # re-split claims with a compound subject once
    full_source_tokens: int = 30_000           # judge sees whole documents if they fit; else BM25 top_k (0 = always BM25)


BASELINE = Config(split_prompt="split-v1", judge_prompt="judge-v1", coverage=False, acronyms=False,
                  compound_resplit=False, anchor_window=2, surname_rule=False, full_source_tokens=0)   # the Milestone 2 pipeline


@dataclass
class ClaimResult:
    claim: str
    spans: list[tuple[int, int]]
    checkable: bool
    verdict: str
    judge_verdict: str
    reason: str
    missing_parts: list[str]
    evidence: list[dict]
    anchors: list[dict]
    failures: list[dict]
    checked_entities: list[dict]
    passages: list[dict]
    added_names: list[str] = field(default_factory=list)
    forced_checkable: bool = False
    resplit: bool = False
    compound_resplit: bool = False
    judge_confidence: int | None = None
    dangling_pronoun: bool = False
    judge_quotes: list[dict] = field(default_factory=list)   # raw, before verification


@dataclass
class Report:
    answer: str
    sources: list[dict]
    claims: list[ClaimResult]
    unchecked: list[dict]
    dropped_claims: list[dict]
    usage: dict
    config: dict
    counts: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def grounded_rate(self, lenient_unverified: bool = False) -> float | None:
        return grounded_rate(self.to_dict(), lenient_unverified)


def grounded_rate(report: dict, lenient_unverified: bool = False) -> float | None:
    """Share of checkable claims that are grounded: "supported" (and "unverified" only with
    lenient_unverified). not_checkable claims are left out. None if there are no checkable claims."""
    ok = ("supported", "unverified") if lenient_unverified else ("supported",)
    checkable = [c for c in report["claims"] if c["verdict"] != "not_checkable"]
    return sum(c["verdict"] in ok for c in checkable) / len(checkable) if checkable else None


def exit_code(report: dict, fail_under: float | None, lenient_unverified: bool = False) -> int:
    """CLI exit status for --fail-under: 1 if the grounded rate is below the threshold, else 0.
    By default "unverified" counts as not grounded (--lenient-unverified changes that)."""
    if fail_under is None:
        return 0
    rate = grounded_rate(report, lenient_unverified)
    return 0 if rate is None or rate >= fail_under else 1


def _as_sources(sources) -> list[Source]:
    if isinstance(sources, dict):
        return [s if isinstance(s, Source) else Source(k, s) for k, s in sources.items()]
    return [s if isinstance(s, Source) else Source(f"doc{i}", s) for i, s in enumerate(sources)]


def check(answer: str, sources, *, config: Config = Config(), model: str = DEFAULT_MODEL, max_cost: float = 1.00,
          llm: LLM | None = None, run_label: str = "") -> Report:
    """Check every claim in `answer` against `sources` (list of Source/str, or {id: text})."""
    srcs = _as_sources(sources)
    by_id = {s.id: s for s in srcs}
    llm = llm or LLM(model=model, meter=Meter(max_cost=max_cost, run_label=run_label))
    normalized = {s.id: normalize(s.text) for s in srcs}
    retriever = Retriever(srcs)

    claims, dropped = split_mod.split(answer, llm, config.split_prompt)
    regions = split_mod.uncovered(answer, [sp for c in claims for sp in c.spans])
    first_pass_uncovered = len(regions)
    if config.coverage and regions:
        only = split_mod.uncovered_sentences(answer, regions)
        more, more_dropped = split_mod.split(answer, llm, config.split_prompt, only=only)
        seen = {c.text for c in claims}
        claims += [c for c in more if c.text not in seen]
        dropped += more_dropped
        regions = split_mod.uncovered(answer, [sp for c in claims for sp in c.spans])
    compound_changed = 0
    if config.compound_resplit:
        claims, compound_changed, more_dropped = split_mod.split_compounds(answer, claims, llm, config.split_prompt)
        dropped += more_dropped
    claims.sort(key=lambda c: c.spans[0])

    full = None
    if config.full_source_tokens:
        joined = "\n".join(s.text for s in srcs)
        if llm.count_tokens(joined) <= config.full_source_tokens:
            full = [Passage(s.id, 0, len(s.text), s.text) for s in srcs]

    results = []
    for c in claims:
        passages = (full or retriever.top(c.text, config.top_k)) if c.checkable else []
        if c.checkable:
            j = judge_mod.judge(c.text, passages, llm, config.judge_prompt)
        else:
            j = {"verdict": "not_checkable", "quotes": [], "anchors": [], "missing_parts": [],
                 "reason": "marked not checkable by the splitter"}
        v: VerifyResult = verify(
            c.text, j["verdict"], [Quote(q["doc_id"], q["text"]) for q in j["quotes"]], by_id,
            checkable=c.checkable, _normalized=normalized, missing_parts=j["missing_parts"],
            anchors=[Quote(q["doc_id"], q["text"]) for q in j["anchors"]], acronyms=config.acronyms,
            anchor_window=config.anchor_window, surname_rule=config.surname_rule)
        results.append(ClaimResult(
            claim=c.text, spans=c.spans, checkable=c.checkable,
            verdict=v.verdict if config.verifier else j["verdict"], judge_verdict=j["verdict"], reason=j["reason"],
            missing_parts=j["missing_parts"], evidence=[asdict(e) for e in v.evidence],
            anchors=[asdict(e) for e in v.anchors], failures=[asdict(f) for f in v.failures],
            checked_entities=v.checked_entities,
            passages=[{"doc_id": p.doc_id, "start": p.start, "end": p.end} for p in passages],
            added_names=c.added_names, forced_checkable=c.forced_checkable, resplit=c.resplit,
            compound_resplit=c.compound_resplit, judge_confidence=j.get("confidence"), judge_quotes=j["quotes"],
            dangling_pronoun=c.compound_resplit and split_mod.has_group_pronoun(c.text)))

    unchecked = [{"start": a, "end": b, "text": answer[a:b]} for a, b in regions]
    counts = {v: sum(r.verdict == v for r in results) for v in ("supported", "unverified", "contradicted", "unsupported", "not_checkable")}
    counts.update(
        claims=len(results), dropped=len(dropped), unchecked_regions=len(unchecked),
        uncovered_before_resplit=first_pass_uncovered, compound_claims_resplit=compound_changed,
        judge_input="full_source" if full else "bm25",
        dangling_pronoun=sum(r.dangling_pronoun for r in results),
        demoted_by_verifier=sum(r.judge_verdict != r.verdict for r in results),
        claims_with_pronoun=sum(bool(PRONOUN.search(r.claim)) for r in results),
        unresolved_reference=sum(any(f["code"] == "unresolved_reference" for f in r.failures) for r in results),
        claims_with_added_names=sum(bool(r.added_names) for r in results),
        forced_checkable=sum(r.forced_checkable for r in results))
    return Report(answer=answer, sources=[{"id": s.id, "chars": len(s.text)} for s in srcs], claims=results,
                  unchecked=unchecked, dropped_claims=dropped, usage=llm.meter.summary(), counts=counts,
                  config={"model": llm.model, **asdict(config)})
