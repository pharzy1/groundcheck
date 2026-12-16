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

Matched false-alarm rates: false-supported is read off each system's confidence curve at the same
false-alarm rate (eval/metrics.py: linear interpolation between neighbouring thresholds, never
extrapolation). Here a curve is used only at thresholds t >= 6, where a claim is called supported
only if the judge itself said "supported" (any confidence or higher). Lower thresholds would count
claims the judge called unsupported as supported; a false-alarm rate a system reaches only that way
is reported as not reachable. Paired bootstrap over responses (1,000 resamples, eval/test_run.py seed);
resamples where either curve can't reach the target are counted and left out of the interval.

  python eval/second_pass.py --max-cost 1.00     # the run (writes results/dev/second-pass.json)
  python eval/second_pass.py --replay            # rescore from the LLM cache only ($0); keeps the run's cost fields
"""
import random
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


MIN_T = 6   # thresholds below this call judge-"unsupported" claims supported


def _by_row(items):
    d = {}
    for i, s, g in items:
        d.setdefault(i, []).append((s, g))
    return d


def matched(rows_o, arm_o, rows_b, arm_b, fa_target, n=None, seed=None):
    """FS(ours) - FS(base) at the same false-alarm rate, both curves restricted to t >= MIN_T."""
    n, seed = n or T.N_BOOT, seed or T.SEED
    io, ib = M.items_for(rows_o, arm_o, "strict"), M.items_for(rows_b, arm_b, "strict")
    bo, bb = _by_row(io), _by_row(ib)

    def at(sample):
        co = [(t, fa, fs) for t, fa, fs in M.curve_points([x for j in sample for x in bo.get(j, [])]) if t >= MIN_T]
        cb = [(t, fa, fs) for t, fa, fs in M.curve_points([x for j in sample for x in bb.get(j, [])]) if t >= MIN_T]
        return M.fs_at(co, fa_target), M.fs_at(cb, fa_target)
    idx = list(range(len(rows_o)))
    fo, fb = at(idx)
    rng = random.Random(seed)
    ds = []
    for _ in range(n):
        a, b = at([rng.choice(idx) for _ in idx])
        if a is not None and b is not None:
            ds.append(a - b)
    ds.sort()
    out = {"false_alarm_rate": round(fa_target, 3),
           "fs_ours": round(fo, 3) if fo is not None else "not reachable",
           "fs_base": round(fb, 3) if fb is not None else "not reachable"}
    if fo is not None and fb is not None:
        out["diff"] = round(fo - fb, 3)
        out["diff_ci95"] = [round(ds[int(0.025 * len(ds))], 3), round(ds[max(0, int(0.975 * len(ds)) - 1)], 3)]
    out["resamples_not_reachable"] = n - len(ds)
    return out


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


def score(rows_a, rows_final, rows_2):
    arms = {"(a) plain judge": (rows_a, "a"), "(final) shipped config": (rows_final, "c"),
            "(final) + second pass": (rows_2, "c")}
    results = {n: {op: T.with_ci(T.at_threshold(rows, k)) for op, k in T.OPERATING.items()} for n, (rows, _) in arms.items()}
    curves = {n: [{"t": t, "false_alarm_rate": round(fa, 4), "false_supported_rate": round(fs, 4)}
                  for t, fa, fs in M.curve_points([(s, g) for _, s, g in M.items_for(rows, arm, "strict")])]
              for n, (rows, arm) in arms.items()}
    def fa(name, op):   # exact rate from counts (rounded rates can fall just outside a curve)
        r = results[name][op]
        return r["false_alarms"] / r["gold_supported_claims"]
    targets = sorted({fa("(final) shipped config", op) for op in T.OPERATING} | {fa("(a) plain judge", "any confidence")})
    m = {"(final)+2nd vs (final)": [matched(rows_2, "c", rows_final, "c", fa) for fa in targets],
         "(final)+2nd vs (a)": [matched(rows_2, "c", rows_a, "a", fa) for fa in targets],
         "(final) vs (a)": [matched(rows_final, "c", rows_a, "a", fa) for fa in targets]}
    own = fa("(final) + second pass", "any confidence")
    extra = {"note": "added after seeing the results: matched at the second pass's own any-confidence false-alarm rate",
             "(final)+2nd vs (final)": matched(rows_2, "c", rows_final, "c", own),
             "(final)+2nd vs (a)": matched(rows_2, "c", rows_a, "a", own)}
    return {"results": results, "curves": curves, "matched_method": "curves at t >= 6 only; see eval/second_pass.py docstring",
            "matched": m, "matched_added_after_results": extra}


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--max-cost", type=float)
    g.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    ids = dev.ids("dev")
    test = set(T.test_ids())
    assert len(ids) == 150 and not set(ids) & test, "dev ids only"
    t0 = time.time()
    out_path = ROOT / "results/dev/second-pass.json"

    if a.replay:
        import tempfile
        from groundcheck import llm as llm_mod
        llm_mod.USAGE_LOG = Path(tempfile.mkdtemp()) / "usage.jsonl"
        llm = LLM(meter=Meter(max_cost=0, run_label="replay"))
        rows_final = dev.run(Config(), ids, llm)
        rows_a = dev.baseline_rows(rows_final, llm)
        rows_2, log = apply(rows_final, llm)
        out = json.loads(out_path.read_text())
        assert out["second_pass"]["calls"] == len(log) and out["second_pass"]["downgraded"] == sum(not x["entailed"] for x in log)
        out["gold_unsupported_claims"] = sum(any(M.overlaps(c["spans"], g) for g in r["gold"])
                                             for r in rows_final for c in r["report"]["claims"] if c["verdict"] != "not_checkable")
        out.pop("matched_added_after_results", None)
        out.update(score(rows_a, rows_final, rows_2))
        out_path.write_text(json.dumps(out, indent=1) + "\n")
        print(f"replayed from cache: {llm.meter.calls} API calls")
        return

    llm1 = LLM(meter=Meter(max_cost=a.max_cost, run_label="dev:second-pass:first"))
    rows_final = dev.run(Config(), ids, llm1)
    rows_a = dev.baseline_rows(rows_final, llm1)
    eligible = sum(len(select(r["report"]["claims"])) for r in rows_final)
    print(f"first pass + plain judge: {llm1.meter.calls} API calls, ${llm1.meter.cost_usd:.4f}; second-pass calls: {eligible}")
    llm2 = LLM(meter=Meter(max_cost=max(0.0, a.max_cost - llm1.meter.cost_usd), run_label="dev:second-pass"))
    rows_2, log = apply(rows_final, llm2)
    checkable = sum(c["verdict"] != "not_checkable" for r in rows_final for c in r["report"]["claims"])
    gold_unsup = sum(any(M.overlaps(c["spans"], g) for g in r["gold"])
                     for r in rows_final for c in r["report"]["claims"] if c["verdict"] != "not_checkable")
    m2 = llm2.meter
    out = {"label": "DEV ONLY (150 RAGTruth train responses, tuned on heavily); not the held-out test",
           "date": time.strftime("%Y-%m-%d"), "responses": len(ids), "checkable_claims": checkable,
           "gold_unsupported_claims": gold_unsup,
           "rule": {"max_confidence": MAX_CONFIDENCE, "min_coverage": MIN_COVERAGE, "cap_share": CAP_SHARE, "prompt": VERSION},
           "second_pass": {"calls": len(log), "by_reason": {k: sum(x["why"] == k for x in log) for k in ("confidence", "coverage", "both")},
                           "downgraded": sum(not x["entailed"] for x in log),
                           "downgraded_gold_unsupported": sum((not x["entailed"]) and x["gold_unsupported"] for x in log),
                           "downgraded_gold_supported": sum((not x["entailed"]) and not x["gold_unsupported"] for x in log),
                           "selected_gold_unsupported": sum(x["gold_unsupported"] for x in log),
                           "added_cost_per_1000_claims_usd": round(1000 * m2.cost_if_uncached_usd / checkable, 4),
                           "uncached_calls": m2.calls,
                           "median_call_latency_s": round(statistics.median(m2.latencies), 2) if m2.latencies else None},
           "first_pass_cost_usd": round(llm1.meter.cost_usd, 4), "second_pass_cost_usd": round(m2.cost_usd, 4),
           "project_total_usd": round(project_spent(), 4), "wall_s": round(time.time() - t0, 1)}
    out.update(score(rows_a, rows_final, rows_2))
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("second_pass", "first_pass_cost_usd", "second_pass_cost_usd", "project_total_usd")}, indent=1))


if __name__ == "__main__":
    main()
