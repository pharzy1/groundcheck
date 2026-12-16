"""Write results/test/scored-claims.json and results/test/cost-latency.json from the test run's local
outputs (results/full/test-results-rows.json and usage/usage.jsonl). Run once, after the test run;
the outputs are committed so anyone can check the numbers with `make data && make score`.

What is kept, per arm, response and claim: answer-span offsets, verdict, judge verdict, judge
confidence; for quotes, the cited document id, offsets in that document and a 12-hex-digit hash of
the normalized quote. No claim text, answer text, quote text or source text. Answer and source
offsets point into RAGTruth's own files (downloaded by `make data`).
"""
import hashlib
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ragtruth import record  # noqa: E402

from groundcheck.normalize import norm  # noqa: E402
from groundcheck.verify import locate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUN = "test:test-results"
ARMS = {"a": "(a) plain baseline", "c": "(c) old strict pipeline", "final": "(final)"}


def qhash(text: str) -> str:
    return hashlib.sha256(norm(text).encode()).hexdigest()[:12]


def claim_out(c, arm, sources):
    out = {"spans": c["spans"], "verdict": c["verdict"], "judge_verdict": c["judge_verdict"],
           "judge_confidence": c.get("judge_confidence")}
    if arm != "a":                                   # the plain judge gives no quotes
        out["evidence"] = [[e["doc_id"], e["start"], e["end"]] for e in c.get("evidence") or []]
        jq = []
        for q in c.get("judge_quotes") or []:
            src = next((s for s in sources if s.id == q["doc_id"]), None)
            ev = locate(q["text"], src) if src is not None and q["text"].strip() else None
            jq.append([q["doc_id"], ev.start if ev else None, ev.end if ev else None, qhash(q["text"])])
        out["judge_quotes"] = jq
    return out


def scored():
    rows = json.loads((ROOT / "results/full/test-results-rows.json").read_text())
    out = {"label": "test run, per-claim scored outputs (no text; offsets into RAGTruth files)",
           "ragtruth_commit": "c103204b9ce28d6bbad859304bf30de72b8ed8fe", "arms": {}}
    for arm, name in ARMS.items():
        resp = []
        for r in rows[arm]:
            sources = record(r["id"])["sources"]
            resp.append({"id": r["id"], "judge_input": r["report"]["counts"]["judge_input"],
                         "dropped_quotes": r["report"]["counts"]["dropped_quotes"],
                         "claims": [claim_out(c, arm, sources) for c in r["report"]["claims"]]})
        out["arms"][name] = resp
    return out


def cost_latency(checkable_claims: int):
    """Cost per 1,000 checkable claims and median uncached call latency, from the run's usage log.
    Both systems are scored on the same claims, so both include the splitting calls."""
    calls = [r for r in map(json.loads, (ROOT / "usage/usage.jsonl").open()) if r["run"] == RUN and not r["cached"]]
    split = [r for r in calls if r["purpose"] in ("split", "resplit", "compound")]
    judge = {"(final)": [r for r in calls if r["purpose"] == "judge" and r.get("prompt_version") == "judge-q1"],
             "(a) plain baseline": [r for r in calls if r["purpose"] == "baseline"]}
    split_cost = sum(r["cost_usd"] for r in split)
    out = {"label": "test run cost and latency, from usage/usage.jsonl (uncached calls of run 'test:test-results')",
           "checkable_claims": checkable_claims,
           "splitting_cost_per_1000_claims_usd": round(1000 * split_cost / checkable_claims, 3),
           "median_split_call_latency_s": round(statistics.median(r["latency_s"] for r in split if r["purpose"] == "split"), 2)}
    for name, js in judge.items():
        out[name] = {"judge_calls": len(js),
                     "cost_per_1000_claims_usd": round(1000 * (split_cost + sum(r["cost_usd"] for r in js)) / checkable_claims, 3),
                     "median_judge_call_latency_s": round(statistics.median(r["latency_s"] for r in js), 2)}
    return out


def main():
    s = scored()
    (ROOT / "results/test/scored-claims.json").write_text(json.dumps(s, separators=(",", ":")) + "\n")
    checkable = sum(c["verdict"] != "not_checkable" for r in s["arms"]["(final)"] for c in r["claims"])
    (ROOT / "results/test/cost-latency.json").write_text(json.dumps(cost_latency(checkable), indent=1) + "\n")


if __name__ == "__main__":
    main()
