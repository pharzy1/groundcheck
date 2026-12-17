"""`make score`: check the test-run numbers without an API key and without the LLM cache.

Inputs: the committed per-claim outputs (results/test/scored-claims.json), the committed usage log,
and RAGTruth's human labels and texts (`make data`). It rebuilds the scored rows, recomputes every
test number with the same scoring code the run used (eval/test_run.py, eval/metrics.py) and checks
them against results/test/test-results.json, results/test/cost-latency.json and the README table.

What it can't recompute: how the 83 quotes the verifier dropped split into "near miss" and "not in
source" (that needs the judge's own quote text, which isn't committed). It checks their count.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_scored as X  # noqa: E402
import metrics as M  # noqa: E402
import readme  # noqa: E402
import test_run as T  # noqa: E402
from ragtruth import record  # noqa: E402

from groundcheck.normalize import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARM_KIND = {"(a) plain baseline": "a", "(c) old strict pipeline": "c", "(final)": "c"}
FAIL = []


def check(what, ok):
    print(("ok    " if ok else "FAIL  ") + what)
    if not ok:
        FAIL.append(what)


def rebuild(scored):
    """Rows in the shape the scoring code reads, with gold labels and quote texts from RAGTruth."""
    recs, arms, hashes_ok, quotes, located = {}, {}, 0, 0, 0
    for name, resp in scored["arms"].items():
        rows = []
        for r in resp:
            rec = recs.get(r["id"]) or recs.setdefault(r["id"], record(r["id"]))
            src = {s.id: s.text for s in rec["sources"]}
            claims = []
            for c in r["claims"]:
                c = dict(c)
                c["evidence"] = [{"doc_id": d, "start": a, "end": b, "text": src[d][a:b]} for d, a, b in c.get("evidence", [])]
                for d, a, b, h in c.get("judge_quotes", []):
                    quotes += 1
                    if a is not None:
                        located += 1
                        hashes_ok += hashlib.sha256(norm(src[d][a:b]).encode()).hexdigest()[:12] == h
                claims.append(c)
            rows.append({"id": r["id"], "gold": rec["gold"], "report": {"claims": claims, "counts": {
                "judge_input": r["judge_input"], "dropped_quotes": r["dropped_quotes"]}}})
        arms[name] = rows
    return arms, {"quotes": quotes, "located": located, "hash_matches": hashes_ok}


def recompute(arms):
    """The same computation as eval/test_run.py / eval/reproduce.py, from the rebuilt rows."""
    final, a, c = arms["(final)"], arms["(a) plain baseline"], arms["(c) old strict pipeline"]
    results = {n: {op: T.with_ci(T.at_threshold(rows, k)) for op, k in T.OPERATING.items()} for n, rows in arms.items()}
    curves = {n: [{"t": t, "false_alarm_rate": round(fa, 4), "false_supported_rate": round(fs, 4)}
                  for t, fa, fs in M.curve_points([(s, g) for _, s, g in M.items_for(rows, ARM_KIND[n], "strict")])]
              for n, rows in arms.items()}
    targets = sorted({results["(final)"][op]["false_alarm_rate"]["value"] for op in T.OPERATING}
                     | {results["(a) plain baseline"]["any confidence"]["false_alarm_rate"]["value"]})
    matched = {"(final) vs (a)": [M.paired_bootstrap(final, "c", "strict", a, fa, n=T.N_BOOT, seed=T.SEED, base_arm="a") for fa in targets],
               "(final) vs (c)": [M.paired_bootstrap(final, "c", "strict", c, fa, n=T.N_BOOT, seed=T.SEED, base_arm="c") for fa in targets]}
    out = {"responses": len(final), "gold_positive_responses": sum(bool(r["gold"]) for r in final),
           "checkable_claims": sum(x["verdict"] != "not_checkable" for r in final for x in r["report"]["claims"]),
           "judge_input_paths": {p: sum(r["report"]["counts"]["judge_input"] == p for r in final) for p in ("full_source", "bm25")},
           "dropped_quotes_final": sum(r["report"]["counts"]["dropped_quotes"] for r in final),
           "results": results, "curves": curves, "matched": matched,
           "displayed": T.integrity(final, "evidence")}
    return json.loads(json.dumps(out))


def main():
    committed = json.loads((ROOT / "results/test/test-results.json").read_text())
    scored = json.loads((ROOT / "results/test/scored-claims.json").read_text())
    arms, q = rebuild(scored)
    new = recompute(arms)
    for k in ("responses", "gold_positive_responses", "checkable_claims", "judge_input_paths", "dropped_quotes_final"):
        check(f"{k}: {new[k]}", new[k] == committed[k])
    for k, what in (("results", "every arm and operating point, with CIs"), ("curves", "confidence curves"),
                    ("matched", "matched false-alarm comparisons, with CIs")):
        check(f"{k}: {what}", new[k] == committed[k])
    integ = committed["integrity"]
    disp = integ["(final) displayed quotes (verified)"]
    check(f"displayed quotes: {new['displayed']['quotes']}, found word for word in the cited document: "
          f"{new['displayed']['quotes'] - new['displayed']['not_in_source']['count'] - new['displayed']['near_miss']['count'] - new['displayed']['wrong_doc']['count']}",
          new["displayed"] == disp)
    before = integ["(final) judge-q1 quotes before verification"]
    not_found = sum(before[k]["count"] for k in ("not_in_source", "near_miss", "wrong_doc"))
    fq = sum(len(x.get("judge_quotes", [])) for r in scored["arms"]["(final)"] for x in r["claims"])
    fl = sum(x[1] is not None for r in scored["arms"]["(final)"] for c in r["claims"] for x in c.get("judge_quotes", []))
    check(f"judge quotes before verification: {fq}, located {fl}, dropped {fq - fl}", fq == before["quotes"] and fq - fl == not_found)
    check(f"located judge quotes, both quoting arms, match their hash ({q['hash_matches']} of {q['located']})", q["hash_matches"] == q["located"])
    cl = X.cost_latency(new["checkable_claims"])
    check("cost per 1,000 claims and median latency (from usage/usage.jsonl)",
          json.loads(json.dumps(cl)) == json.loads((ROOT / "results/test/cost-latency.json").read_text()))
    d = dict(committed, results=new["results"], responses=new["responses"],
             gold_positive_responses=new["gold_positive_responses"], checkable_claims=new["checkable_claims"])
    readme_text = (ROOT / "README.md").read_text()
    check("README results block", readme.block(d, cl) in readme_text)
    import reanalysis as RA
    ra = RA.compute(arms)
    check("post-hoc matched reanalysis (results/test/posthoc-matched-reanalysis.json and .md)",
          ra == json.loads(RA.OUT_JSON.read_text()) and RA.render(ra) == RA.OUT_MD.read_text())
    print("not recomputed (needs the judge's quote text): the near-miss / not-in-source split of the dropped quotes, "
          "and the post-hoc classes in results/test/posthoc-altered-quotes.json")
    if FAIL:
        sys.exit(f"{len(FAIL)} check(s) differ")
    print("all test numbers recomputed from committed outputs + RAGTruth labels: identical")


if __name__ == "__main__":
    main()
