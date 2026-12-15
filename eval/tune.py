"""Run one pipeline config over dev-tune (or, once, dev-check) and score it.

Metrics (positive class = hallucinated):
  response level   gold positive = the response has >= 1 human-labelled span; predicted positive =
                   >= 1 claim ends unsupported or contradicted. Precision, recall, F1.
  false-supported  claims whose answer span(s) overlap a human span ("gold-unsupported" claims):
                   share whose final verdict is supported.
  overturn rate    of claims the judge called supported or contradicted, share the verifier changed.
  missed spans     human spans with no overlapping unsupported/contradicted claim, by why: covered
                   only by supported claims, only by not_checkable claims, by unchecked text, or by
                   nothing at all. An unchecked or not_checkable region over a human span is a miss.
  mid-sentence     share of located evidence quotes that do not end at a sentence end.
  cost             actual spend, and what the run would cost with an empty cache.

Usage:
  python eval/tune.py --label baseline --config baseline            # dev-tune
  python eval/tune.py --set dev-check --label final --config final  # once; later runs need --post-hoc
"""
import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ragtruth import record  # noqa: E402

from groundcheck.llm import LLM, Meter, project_spent  # noqa: E402
from groundcheck.pipeline import BASELINE, Config, check  # noqa: E402
from groundcheck.sentences import sentences  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FLAGGED = ("unsupported", "contradicted")

CONFIGS = {
    "baseline": BASELINE,
    "+coverage": replace(BASELINE, coverage=True),
    "+judge-v2": replace(BASELINE, coverage=True, judge_prompt="judge-v2"),
    "+split-v2": replace(BASELINE, coverage=True, judge_prompt="judge-v2", split_prompt="split-v2"),
    "+acronyms": replace(BASELINE, coverage=True, judge_prompt="judge-v2", split_prompt="split-v2", acronyms=True),
    "+split-v3": replace(BASELINE, coverage=True, judge_prompt="judge-v2", split_prompt="split-v3", acronyms=True),
    "+judge-v3": replace(BASELINE, coverage=True, judge_prompt="judge-v3", split_prompt="split-v3", acronyms=True),
    "+v4": Config(),   # split-v4 + judge-v4 = final
}
CONFIGS["final"] = CONFIGS["+v4"]


def overlaps(spans, a, b):
    return any(s < b and a < e for s, e in spans)


def score(rows):
    tp = fp = fn = tn = 0
    gold_claims = fs = judged = overturned = quotes = mid = 0
    missed = {"supported_only": 0, "not_checkable": 0, "unchecked": 0, "nothing": 0}
    gold_spans = 0
    for r in rows:
        rep, gold = r["report"], r["gold"]
        pos = bool(gold)
        pred = any(c["verdict"] in FLAGGED for c in rep["claims"])
        tp += pos and pred; fp += (not pos) and pred; fn += pos and not pred; tn += (not pos) and not pred
        for c in rep["claims"]:
            if c["judge_verdict"] in ("supported", "contradicted"):
                judged += 1
                overturned += c["verdict"] != c["judge_verdict"]
            if any(overlaps(c["spans"], g["start"], g["end"]) for g in gold):
                gold_claims += 1
                fs += c["verdict"] == "supported"
            for e in c["evidence"]:
                quotes += 1
                ends = {b for _, b in r["sentences"][e["doc_id"]]}
                mid += e["end"] not in ends
        for g in gold:
            gold_spans += 1
            over = [c for c in rep["claims"] if overlaps(c["spans"], g["start"], g["end"])]
            if any(c["verdict"] in FLAGGED for c in over):
                continue
            if any(u["start"] < g["end"] and g["start"] < u["end"] for u in rep["unchecked"]):
                missed["unchecked"] += 1
            elif over and all(c["verdict"] == "not_checkable" for c in over):
                missed["not_checkable"] += 1
            elif over:
                missed["supported_only"] += 1
            else:
                missed["nothing"] += 1
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    claims = [c for r in rows for c in r["report"]["claims"]]
    return {
        "responses": len(rows), "gold_positive": tp + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(p, 3), "recall": round(rc, 3), "f1": round(2 * p * rc / (p + rc), 3) if p + rc else 0.0,
        "gold_unsupported_claims": gold_claims, "false_supported": fs,
        "false_supported_rate": round(fs / gold_claims, 3) if gold_claims else None,
        "judged_claims": judged, "overturned": overturned, "overturn_rate": round(overturned / judged, 3) if judged else None,
        "gold_spans": gold_spans, "gold_spans_missed": sum(missed.values()), "missed_by": missed,
        "claims": len(claims), "supported": sum(c["verdict"] == "supported" for c in claims),
        "not_checkable": sum(c["verdict"] == "not_checkable" for c in claims),
        "unchecked_regions": sum(len(r["report"]["unchecked"]) for r in rows),
        "uncovered_before_resplit": sum(r["report"]["counts"]["uncovered_before_resplit"] for r in rows),
        "claims_with_added_names": sum(bool(c["added_names"]) for c in claims),
        "forced_checkable": sum(c["forced_checkable"] for c in claims),
        "judge_missing_parts": sum(any(f["code"] == "judge_missing_parts" for f in c["failures"]) for c in claims),
        "anchors_used": sum(len(c["anchors"]) for c in claims),
        "anchor_too_far": sum(any(f["code"] == "anchor_too_far" for f in c["failures"]) for c in claims),
        "quotes": quotes, "quotes_mid_sentence": mid, "mid_sentence_rate": round(mid / quotes, 3) if quotes else None,
        "failure_codes": _codes(claims),
    }


def _codes(claims):
    out = {}
    for c in claims:
        for f in c["failures"]:
            out[f["code"]] = out.get(f["code"], 0) + 1
    return dict(sorted(out.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--config", required=True, choices=sorted(CONFIGS))
    ap.add_argument("--set", default="dev-tune", choices=["dev-tune", "dev-check"])
    ap.add_argument("--post-hoc", action="store_true")
    ap.add_argument("--max-cost", type=float, default=1.00)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    ids = json.loads((ROOT / "eval/dev_tune.json").read_text())["dev_tune" if a.set == "dev-tune" else "dev_check"]
    out_dir = ROOT / "results" / ("tune" if a.set == "dev-tune" else "dev-check")
    if a.set == "dev-check" and any(out_dir.glob("*.json")) and not a.post_hoc:
        sys.exit("dev-check has already been scored; rerun only with --post-hoc (the result is labelled post-hoc)")
    label = a.label + ("-POST-HOC" if a.post_hoc else "")
    config = CONFIGS[a.config]
    meter = Meter(max_cost=a.max_cost, run_label=f"{a.set}:{label}")
    llm = LLM(meter=meter)
    t0 = time.time()

    def one(rid):
        rec = record(rid)
        rep = check(rec["answer"], rec["sources"], config=config, llm=llm).to_dict()
        return {"id": rid, "task": rec["task"], "gold": rec["gold"], "report": rep,
                "sentences": {s.id: sentences(s.text) for s in rec["sources"]}}

    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, ids))
    m = score(rows)
    m["cost_usd"] = round(meter.cost_usd, 5)
    m["cost_if_uncached_usd"] = round(meter.cost_if_uncached_usd, 5)
    m["cost_per_1000_claims_usd"] = round(1000 * meter.cost_if_uncached_usd / m["claims"], 4) if m["claims"] else None
    m["median_call_latency_s"] = round(statistics.median(meter.latencies), 2) if meter.latencies else None
    m["project_total_usd"] = round(project_spent(), 5)
    m["wall_s"] = round(time.time() - t0, 1)

    summary = {"label": label, "set": a.set, "config": a.config, "config_values": rows[0]["report"]["config"],
               "date": time.strftime("%Y-%m-%d"), "post_hoc": a.post_hoc, "metrics": m,
               "per_response": [{"id": r["id"], "task": r["task"], "gold_spans": len(r["gold"]),
                                 "counts": r["report"]["counts"],
                                 "claims": [{"claim": c["claim"], "spans": c["spans"], "verdict": c["verdict"],
                                             "judge_verdict": c["judge_verdict"], "missing_parts": c["missing_parts"],
                                             "failures": [f["code"] for f in c["failures"]],
                                             "added_names": c["added_names"],
                                             "gold_overlap": any(overlaps(c["spans"], g["start"], g["end"]) for g in r["gold"])}
                                            for c in r["report"]["claims"]],
                                 "unchecked": r["report"]["unchecked"]} for r in rows]}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{label}.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    full = ROOT / "results/full"; full.mkdir(parents=True, exist_ok=True)   # quotes source text: kept local
    (full / f"{a.set}-{label}.json").write_text(json.dumps(rows, ensure_ascii=False) + "\n")
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
