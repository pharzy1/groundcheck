"""`make eval`: regenerate every number of the single test run from the LLM cache and check it
against the committed results/test/test-results.json. Nothing is re-run against the API: the LLM is
cache-only (max_cost 0), so a missing cache entry stops it with CacheMiss instead of spending.
The committed results file is never overwritten.

Needs the RAGTruth data (`make data`) and the cache the run wrote (.cache/llm, or
GROUNDCHECK_CACHE_DIR). The cache is not committed: cached judge outputs quote CNN/Daily Mail and
MS MARCO text.
"""
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dev  # noqa: E402
import metrics as M  # noqa: E402
import test_run as T  # noqa: E402

from groundcheck import llm as llm_mod  # noqa: E402
from groundcheck.llm import LLM, Meter  # noqa: E402
from groundcheck.pipeline import OLD_STRICT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ("responses", "gold_positive_responses", "checkable_claims", "judge_input_paths", "dropped_quotes_final",
           "results", "matched", "integrity", "curves", "sampled_final_ids")


def apply_race_overrides(rows_a):
    """Arm (a) claims whose run-time output the cache lost to the concurrency race (see
    results/test/cache-race-overrides.json). Checks that each listed claim is where the file says."""
    ov = json.loads((ROOT / "results/test/cache-race-overrides.json").read_text())["claims"]
    by_id = {r["id"]: r for r in rows_a}
    changed = 0
    for o in ov:
        c = by_id[o["record"]]["report"]["claims"][o["claim_index"]]
        assert c["claim"] == o["claim"], o
        changed += (c["verdict"], c["judge_confidence"]) != (o["verdict"], o["confidence"])
        c["verdict"], c["judge_verdict"], c["judge_confidence"] = o["verdict"], o["judge_verdict"], o["confidence"]
    print(f"applied {len(ov)} cache-race overrides to arm (a) ({changed} differed from the cache)")


def regenerate() -> dict:
    llm_mod.USAGE_LOG = Path(tempfile.mkdtemp()) / "usage.jsonl"     # replay leaves the project log alone
    llm = LLM(meter=Meter(max_cost=0, run_label="reproduce"))
    ids = T.test_ids()
    rows_final = dev.run(T.FINAL, ids, llm)
    rows_c = dev.run(OLD_STRICT, ids, llm)
    rows_a = dev.baseline_rows(rows_final, llm)
    apply_race_overrides(rows_a)
    arms = {"(a) plain baseline": (rows_a, "a"), "(c) old strict pipeline": (rows_c, "c"), "(final)": (rows_final, "c")}
    results = {n: {op: T.with_ci(T.at_threshold(rows, k)) for op, k in T.OPERATING.items()} for n, (rows, _) in arms.items()}
    curves = {n: [{"t": t, "false_alarm_rate": round(fa, 4), "false_supported_rate": round(fs, 4)}
                  for t, fa, fs in M.curve_points([(s, g) for _, s, g in M.items_for(rows, arm, "strict")])]
              for n, (rows, arm) in arms.items()}
    targets = sorted({results["(final)"][op]["false_alarm_rate"]["value"] for op in T.OPERATING}
                     | {results["(a) plain baseline"]["any confidence"]["false_alarm_rate"]["value"]})
    matched = {"(final) vs (a)": [M.paired_bootstrap(rows_final, "c", "strict", rows_a, fa, n=T.N_BOOT, seed=T.SEED, base_arm="a") for fa in targets],
               "(final) vs (c)": [M.paired_bootstrap(rows_final, "c", "strict", rows_c, fa, n=T.N_BOOT, seed=T.SEED, base_arm="c") for fa in targets]}
    integ = {"(final) judge-q1 quotes before verification": T.integrity(rows_final, "judge_quotes"),
             "(final) displayed quotes (verified)": T.integrity(rows_final, "evidence"),
             "(c) judge-v5 quotes before verification": T.integrity(rows_c, "judge_quotes")}
    rows_file = ROOT / "results/full/test-results-rows.json"   # local only (quotes source text); the post-hoc
    if not rows_file.exists():                                 # analysis reads it
        rows_file.parent.mkdir(parents=True, exist_ok=True)
        rows_file.write_text(json.dumps({"a": rows_a, "c": rows_c, "final": rows_final}, ensure_ascii=False))
    sample = random.Random(T.SEED).sample(range(len(rows_final)), 5)
    out = {"responses": len(ids), "gold_positive_responses": sum(bool(r["gold"]) for r in rows_final),
           "checkable_claims": sum(c["verdict"] != "not_checkable" for r in rows_final for c in r["report"]["claims"]),
           "judge_input_paths": {p: sum(r["report"]["counts"]["judge_input"] == p for r in rows_final) for p in ("full_source", "bm25")},
           "dropped_quotes_final": sum(r["report"]["counts"]["dropped_quotes"] for r in rows_final),
           "results": results, "matched": matched, "integrity": integ, "curves": curves,
           "sampled_final_ids": [rows_final[i]["id"] for i in sample]}
    print(f"replayed {llm.meter.cached_calls} cached calls, {llm.meter.calls} API calls, ${llm.meter.cost_usd:.2f}")
    return json.loads(json.dumps(out))


def main():
    committed = json.loads((ROOT / "results/test/test-results.json").read_text())
    new = regenerate()
    diff = [k for k in COMPARE if new[k] != committed[k]]
    if diff:
        sys.exit(f"DIFFERENT from results/test/test-results.json: {diff}")
    print(f"identical to results/test/test-results.json on {len(COMPARE)} fields: {', '.join(COMPARE)}")


if __name__ == "__main__":
    main()
