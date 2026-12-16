"""Experiment, DEV ONLY: a second-pass entailment check on weakly supported claims.

First pass: the shipped configuration (groundcheck.pipeline.Config(), judge-q1). A claim it calls
"supported" is eligible for the second pass when its judge confidence is <= 3 or its quote coverage
is < 0.5 (defined below). At most ceil(25% of an answer's checkable claims) eligible claims get the
second pass, lowest confidence first, then lowest coverage. The second pass (entail-v1) shows the
judge only the claim and its verified quotes and asks: do these quotes, on their own, state
everything this claim says? "No" makes the claim unsupported.

Content words: tokens [a-z0-9]+ of the normalized text (groundcheck.normalize.norm), minus the
function words in STOP, minus single letters (single digits stay). Quote coverage: the share of a
claim's distinct content words that appear among the tokens of its verified quotes, together.

Scored with the existing code (eval/test_run.py, eval/metrics.py) against the shipped config and the
plain judge (baseline-v2), on the same claims. The test set is not touched: ids must be dev ids.

  python eval/second_pass.py --max-cost 1.00
"""
import argparse
import json
import math
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev  # noqa: E402
import metrics as M  # noqa: E402
import test_run as T  # noqa: E402

from groundcheck.llm import LLM, Meter, project_spent  # noqa: E402
from groundcheck.normalize import norm  # noqa: E402
from groundcheck.pipeline import Config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VERSION = "entail-v1"
MAX_CONFIDENCE = 3
MIN_COVERAGE = 0.5
CAP_SHARE = 0.25
STOP = set("""a an the and or but nor so yet if then than that this these those there here of in on at to
for from by with without about into onto over under between among through during before after above
below up down out off as is are was were be been being am do does did done has have had having it its
it's they them their theirs he him his she her hers we us our ours you your yours i me my mine who whom
whose which what when where why how all any both each few more most other some such no not only own
same too very can will just should would could may might must shall also again further once s t""".split())
SYSTEM = """You check whether quoted evidence states a claim. You get one claim and one or more quotes \
copied from a source document.

Judge only from the quotes. Do not use outside knowledge and do not assume anything the quotes don't say.
Answer entailed = true only if the quotes, read on their own, state everything the claim says (paraphrase
is fine). Answer entailed = false if any part of the claim (a name, number, date, cause, qualifier or
relation) is missing from the quotes or contradicted by them."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["entailed"],
          "properties": {"entailed": {"type": "boolean"}}}


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", norm(text)) if w not in STOP and (len(w) > 1 or w.isdigit())}


def coverage(claim: str, quotes: list[str]) -> float:
    cw = content_words(claim)
    if not cw:
        return 1.0
    qw = set(re.findall(r"[a-z0-9]+", norm(" ".join(quotes))))
    return len(cw & qw) / len(cw)


def select(claims: list[dict]) -> list[tuple[int, str]]:
    """(claim index, reason) for the claims that get the second pass, in priority order."""
    checkable = sum(c["verdict"] != "not_checkable" for c in claims)
    cand = []
    for i, c in enumerate(claims):
        if c["verdict"] != "supported":
            continue
        conf = c.get("judge_confidence") or 0
        cov = coverage(c["claim"], [e["text"] for e in c.get("evidence") or []])
        low_conf, low_cov = conf <= MAX_CONFIDENCE, cov < MIN_COVERAGE
        if low_conf or low_cov:
            cand.append((conf, cov, i, "both" if low_conf and low_cov else "confidence" if low_conf else "coverage"))
    cand.sort()
    return [(i, why) for _, _, i, why in cand[:math.ceil(CAP_SHARE * checkable)]]


def render(claim: str, quotes: list[str]) -> str:
    return "\n".join(f"<quote>{q}</quote>" for q in quotes) + f"\n\n<claim>{claim}</claim>"


def entailed(claim: str, quotes: list[str], llm: LLM) -> bool:
    return llm.json(purpose="entail", version=VERSION, system=SYSTEM, user=render(claim, quotes),
                    schema=SCHEMA, max_tokens=200)["data"]["entailed"]


def apply(rows, llm, workers=6):
    out = json.loads(json.dumps(rows))
    jobs = [(ri, ci, why) for ri, r in enumerate(out) for ci, why in select(r["report"]["claims"])]

    def one(job):
        ri, ci, why = job
        c = out[ri]["report"]["claims"][ci]
        return ri, ci, why, entailed(c["claim"], [e["text"] for e in c["evidence"]], llm)
    log = []
    with ThreadPoolExecutor(workers) as ex:
        for ri, ci, why, ok in ex.map(one, jobs):
            c = out[ri]["report"]["claims"][ci]
            gold = any(M.overlaps(c["spans"], g) for g in out[ri]["gold"])
            log.append({"why": why, "entailed": ok, "gold_unsupported": gold, "confidence": c["judge_confidence"]})
            if not ok:
                c["verdict"] = "unsupported"     # judge_verdict stays "supported": never supported on the curve
    return out, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-cost", type=float, required=True)
    a = ap.parse_args()
    ids = dev.ids("dev")
    test = set(T.test_ids())
    assert len(ids) == 150 and not set(ids) & test, "dev ids only"
    t0 = time.time()

    llm1 = LLM(meter=Meter(max_cost=a.max_cost, run_label="dev:second-pass:first"))
    rows_final = dev.run(Config(), ids, llm1)
    rows_a = dev.baseline_rows(rows_final, llm1)
    eligible = sum(len(select(r["report"]["claims"])) for r in rows_final)
    print(f"first pass + plain judge: {llm1.meter.calls} API calls, ${llm1.meter.cost_usd:.4f}; second-pass calls: {eligible}")

    llm2 = LLM(meter=Meter(max_cost=max(0.0, a.max_cost - llm1.meter.cost_usd), run_label="dev:second-pass"))
    rows_2, log = apply(rows_final, llm2)

    arms = {"(a) plain judge": (rows_a, "a"), "(final) shipped config": (rows_final, "c"),
            "(final) + second pass": (rows_2, "c")}
    results = {n: {op: T.with_ci(T.at_threshold(rows, k)) for op, k in T.OPERATING.items()} for n, (rows, _) in arms.items()}
    targets = sorted({results["(final) shipped config"][op]["false_alarm_rate"]["value"] for op in T.OPERATING}
                     | {results["(a) plain judge"]["any confidence"]["false_alarm_rate"]["value"]})
    matched = {"(final)+2nd vs (final)": [M.paired_bootstrap(rows_2, "c", "strict", rows_final, fa, n=T.N_BOOT, seed=T.SEED, base_arm="c") for fa in targets],
               "(final)+2nd vs (a)": [M.paired_bootstrap(rows_2, "c", "strict", rows_a, fa, n=T.N_BOOT, seed=T.SEED, base_arm="a") for fa in targets],
               "(final) vs (a)": [M.paired_bootstrap(rows_final, "c", "strict", rows_a, fa, n=T.N_BOOT, seed=T.SEED, base_arm="a") for fa in targets]}
    checkable = sum(c["verdict"] != "not_checkable" for r in rows_final for c in r["report"]["claims"])
    m2 = llm2.meter
    out = {"label": "DEV ONLY (150 RAGTruth train responses, tuned on heavily); not the held-out test",
           "date": time.strftime("%Y-%m-%d"), "responses": len(ids), "checkable_claims": checkable,
           "rule": {"max_confidence": MAX_CONFIDENCE, "min_coverage": MIN_COVERAGE, "cap_share": CAP_SHARE,
                    "prompt": VERSION},
           "second_pass": {"calls": len(log), "by_reason": {k: sum(x["why"] == k for x in log) for k in ("confidence", "coverage", "both")},
                           "downgraded": sum(not x["entailed"] for x in log),
                           "downgraded_gold_unsupported": sum((not x["entailed"]) and x["gold_unsupported"] for x in log),
                           "downgraded_gold_supported": sum((not x["entailed"]) and not x["gold_unsupported"] for x in log),
                           "selected_gold_unsupported": sum(x["gold_unsupported"] for x in log),
                           "added_cost_per_1000_claims_usd": round(1000 * m2.cost_if_uncached_usd / checkable, 4),
                           "uncached_calls": m2.calls,
                           "median_call_latency_s": round(statistics.median(m2.latencies), 2) if m2.latencies else None},
           "first_pass_cost_usd": round(llm1.meter.cost_usd, 4), "second_pass_cost_usd": round(m2.cost_usd, 4),
           "results": results, "matched": matched, "project_total_usd": round(project_spent(), 4),
           "wall_s": round(time.time() - t0, 1)}
    (ROOT / "results/dev/second-pass.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("second_pass", "first_pass_cost_usd", "second_pass_cost_usd", "project_total_usd")}, indent=1))


if __name__ == "__main__":
    main()
