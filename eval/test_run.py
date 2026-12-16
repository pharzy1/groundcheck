"""The one test run (TEST_PLAN.md). Refuses to run if results/test/ already has results (a later run
needs --post-hoc and is labelled POST-HOC), or if the config hashes differ from TEST_PLAN.md.

  python eval/test_run.py --hashes        # print the hashes for TEST_PLAN.md
  python eval/test_run.py --estimate      # cost estimate (no paid calls)
  python eval/test_run.py --run           # the test run
"""
import argparse
import hashlib
import inspect
import json
import random
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline  # noqa: E402
import dev  # noqa: E402
import metrics as M  # noqa: E402
from final import classify_quote  # noqa: E402
from ragtruth import record  # noqa: E402

import importlib  # noqa: E402

J = importlib.import_module("groundcheck.judge")
S = importlib.import_module("groundcheck.split")
V = importlib.import_module("groundcheck.verify")   # the module (the package also exports a verify() function)
from groundcheck.llm import DEFAULT_MODEL, LLM, Meter, project_spent  # noqa: E402
from groundcheck.pipeline import OLD_STRICT, Config  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/test"
SEED = 20261220
N_BOOT = 1000
OPERATING = {"any confidence": 1, "confidence >= 4": 4, "confidence = 5": 5}
FINAL = Config()


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def hashes() -> dict:
    split = {"model": DEFAULT_MODEL, "split_prompt": S.PROMPTS[FINAL.split_prompt], "split_schema": S._schema(FINAL.split_prompt),
             "compound": [S.COMPOUND_VERSION, S.COMPOUND_INSTRUCTION, S.COMPOUND.pattern],
             "coverage_glue": sorted(S.GLUE_WORDS), "reported": S.REPORTED.pattern}
    final = {"model": DEFAULT_MODEL, "config": asdict(FINAL), "judge": [J.PROMPTS["judge-q1"], J._schema("judge-q1")],
             "locate_quotes": inspect.getsource(V.locate_quotes), "locate": inspect.getsource(V.locate)}
    old_c = {"model": DEFAULT_MODEL, "config": asdict(OLD_STRICT), "judge": [J.PROMPTS["judge-v5"], J._schema("judge-v5")],
             "verify": inspect.getsource(V)}
    base = {"model": DEFAULT_MODEL, "version": baseline.VERSION, "system": baseline.SYSTEM, "schema": baseline.SCHEMA}
    code = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((ROOT / "src/groundcheck").glob("*.py"))}
    code.update({f: hashlib.sha256((ROOT / "eval" / f).read_bytes()).hexdigest()
                 for f in ("test_run.py", "metrics.py", "baseline.py", "dev.py", "final.py", "ragtruth.py")})
    return {"splitter": sha(split), "final_arm": sha(final), "arm_c_old_strict": sha(old_c),
            "arm_a_baseline": sha(base), "code": sha(code), "test_ids": sha(test_ids())}


def test_ids():
    return json.loads((ROOT / "eval/split.json").read_text())["test"]


def at_threshold(rows, k):
    """Operating point: a "supported" claim with judge confidence below k becomes unsupported."""
    out = json.loads(json.dumps(rows))
    for r in out:
        for c in r["report"]["claims"]:
            if c["verdict"] == "supported" and (c.get("judge_confidence") or 0) < k:
                c["verdict"] = "unsupported"
    return out


def per_response(rows):
    """Per-response counts so bootstrap resamples are cheap."""
    out = []
    for r in rows:
        pred, gold = set(), set()
        for c in r["report"]["claims"]:
            if c["verdict"] in ("unsupported", "contradicted"):
                for a, b in c["spans"]:
                    pred.update(range(a, b))
        for s in r["gold"]:
            gold.update(range(s["start"], s["end"]))
        gu = gs = fs = fa = 0
        for c in r["report"]["claims"]:
            if c["verdict"] == "not_checkable":
                continue
            g = any(M.overlaps(c["spans"], s) for s in r["gold"])
            sup = c["verdict"] == "supported"
            gu += g; gs += not g; fs += g and sup; fa += (not g) and not sup
        flagged = any(c["verdict"] in ("unsupported", "contradicted") for c in r["report"]["claims"])
        out.append({"hit": len(pred & gold), "pred": len(pred), "gold": len(gold), "gu": gu, "gs": gs, "fs": fs, "fa": fa,
                    "pos": bool(r["gold"]), "flag": flagged})
    return out


def summarize(stats):
    t = {k: sum(s[k] for s in stats) for k in ("hit", "pred", "gold", "gu", "gs", "fs", "fa")}
    tp = sum(s["pos"] and s["flag"] for s in stats); fp = sum((not s["pos"]) and s["flag"] for s in stats)
    fn = sum(s["pos"] and not s["flag"] for s in stats)
    div = lambda a, b: a / b if b else 0.0  # noqa: E731
    sp, sr = div(t["hit"], t["pred"]), div(t["hit"], t["gold"])
    rp, rr = div(tp, tp + fp), div(tp, tp + fn)
    return {"span_precision": sp, "span_recall": sr, "span_f1": div(2 * sp * sr, sp + sr),
            "false_supported_rate": div(t["fs"], t["gu"]), "false_alarm_rate": div(t["fa"], t["gs"]),
            "response_precision": rp, "response_recall": rr, "response_f1": div(2 * rp * rr, rp + rr),
            "flagged_responses": tp + fp, "gold_unsupported_claims": t["gu"], "gold_supported_claims": t["gs"],
            "false_supported": t["fs"], "false_alarms": t["fa"]}


def with_ci(rows):
    stats = per_response(rows)
    point = summarize(stats)
    rng = random.Random(SEED)
    boots = [summarize([stats[rng.randrange(len(stats))] for _ in stats]) for _ in range(N_BOOT)]
    out = {}
    for k, v in point.items():
        if isinstance(v, float):
            xs = sorted(b[k] for b in boots)
            out[k] = {"value": round(v, 4), "ci95": [round(xs[int(0.025 * N_BOOT)], 4), round(xs[int(0.975 * N_BOOT) - 1], 4)]}
        else:
            out[k] = v
    return out


def integrity(rows, field):
    per, n = [], 0
    for r in rows:
        srcs = record(r["id"])["sources"]
        cnt = {}
        for c in r["report"]["claims"]:
            for q in c.get(field) or []:
                q = q if "doc_id" in q else {"doc_id": q["doc_id"], "text": q["text"]}
                k, _ = classify_quote({"doc_id": q["doc_id"], "text": q["text"]}, srcs)
                k = {"near_miss_numbers": "near_miss", "near_miss_words": "near_miss"}.get(k, k)
                cnt[k] = cnt.get(k, 0) + 1
        per.append(cnt)
    total = sum(sum(c.values()) for c in per)
    rng = random.Random(SEED)
    out = {"quotes": total}
    for k in ("not_in_source", "near_miss", "wrong_doc"):
        val = sum(c.get(k, 0) for c in per)
        bs = []
        for _ in range(N_BOOT):
            s = [per[rng.randrange(len(per))] for _ in per]
            d = sum(sum(c.values()) for c in s)
            bs.append(1000 * sum(c.get(k, 0) for c in s) / d if d else 0)
        bs.sort()
        out[k] = {"count": val, "per_1000": round(1000 * val / total, 2) if total else None,
                  "ci95": [round(bs[int(0.025 * N_BOOT)], 2), round(bs[int(0.975 * N_BOOT) - 1], 2)]}
    return out


def estimate():
    """Cost estimate from the dev runs, scaled by total source characters (judge input dominates)."""
    s = json.loads((ROOT / "eval/split.json").read_text())
    chars = lambda ids: sum(sum(len(x.text) for x in record(i)["sources"]) for i in ids)  # noqa: E731
    ratio = chars(s["test"]) / chars(s["dev"])
    dev_cost = {"split + re-splits + compound": 0.101, "arm (c) judge-v5": 0.516, "arm (a) baseline-v2": 0.244,
                "final judge-q1 (as baseline-v3 on dev)": 0.340}
    est = {k: round(v * ratio, 3) for k, v in dev_cost.items()}
    total = round(sum(est.values()), 3)
    spent = project_spent()
    return {"source_chars_ratio_test_over_dev": round(ratio, 3), "dev_uncached_cost_per_pass": dev_cost, "test_estimate": est,
            "test_total_estimate": total, "with_50pct_margin": round(1.5 * total, 3), "project_spent": round(spent, 4),
            "project_after_margin": round(spent + 1.5 * total, 3), "cap": 15.0}


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--hashes", action="store_true"); g.add_argument("--estimate", action="store_true"); g.add_argument("--run", action="store_true")
    ap.add_argument("--post-hoc", action="store_true")
    ap.add_argument("--max-cost", type=float, default=8.0)
    a = ap.parse_args()
    if a.hashes:
        return print(json.dumps(hashes(), indent=1))
    if a.estimate:
        return print(json.dumps(estimate(), indent=1))

    plan = (ROOT / "TEST_PLAN.md").read_text()
    want = dict(re.findall(r"^\| `(\w+)` \| `([0-9a-f]{16})` \|$", plan, re.M))
    got = hashes()
    if want != got:
        sys.exit(f"config hashes differ from TEST_PLAN.md:\nplan {want}\nnow  {got}")
    if any(OUT.glob("*.json")) and not a.post_hoc:
        sys.exit("test has already been run; a later run needs --post-hoc and is labelled POST-HOC")
    label = "test-results" + ("-POST-HOC" if a.post_hoc else "")
    meter = Meter(max_cost=a.max_cost, run_label=f"test:{label}")
    llm = LLM(meter=meter)
    t0 = time.time()
    ids = test_ids()

    rows_final = dev.run(FINAL, ids, llm)
    rows_c = dev.run(OLD_STRICT, ids, llm)
    for rf, rc in zip(rows_final, rows_c):
        assert [c["claim"] for c in rf["report"]["claims"]] == [c["claim"] for c in rc["report"]["claims"]]
    rows_a = dev.baseline_rows(rows_final, llm)

    arms = {"(a) plain baseline": (rows_a, "a"), "(c) old strict pipeline": (rows_c, "c"), "(final)": (rows_final, "c")}
    results = {}
    for name, (rows, _) in arms.items():
        results[name] = {op: with_ci(at_threshold(rows, k)) for op, k in OPERATING.items()}
    curves = {name: [{"t": t, "false_alarm_rate": round(fa, 4), "false_supported_rate": round(fs, 4)}
                     for t, fa, fs in M.curve_points([(s, g) for _, s, g in M.items_for(rows, arm, "strict")])]
              for name, (rows, arm) in arms.items()}
    targets = sorted({results["(final)"][op]["false_alarm_rate"]["value"] for op in OPERATING}
                     | {results["(a) plain baseline"]["any confidence"]["false_alarm_rate"]["value"]})
    matched = {"(final) vs (a)": [M.paired_bootstrap(rows_final, "c", "strict", rows_a, fa, n=N_BOOT, seed=SEED, base_arm="a") for fa in targets],
               "(final) vs (c)": [M.paired_bootstrap(rows_final, "c", "strict", rows_c, fa, n=N_BOOT, seed=SEED, base_arm="c") for fa in targets]}
    integ = {"(final) judge-q1 quotes before verification": integrity(rows_final, "judge_quotes"),
             "(final) displayed quotes (verified)": integrity(rows_final, "evidence"),
             "(c) judge-v5 quotes before verification": integrity(rows_c, "judge_quotes")}
    rng = random.Random(SEED)
    sample = rng.sample(range(len(rows_final)), 5)
    payload = {"label": label, "date": time.strftime("%Y-%m-%d"), "post_hoc": a.post_hoc, "hashes": got,
               "responses": len(ids), "gold_positive_responses": sum(bool(r["gold"]) for r in rows_final),
               "checkable_claims": sum(c["verdict"] != "not_checkable" for r in rows_final for c in r["report"]["claims"]),
               "judge_input_paths": {p: sum(r["report"]["counts"]["judge_input"] == p for r in rows_final) for p in ("full_source", "bm25")},
               "dropped_quotes_final": sum(r["report"]["counts"]["dropped_quotes"] for r in rows_final),
               "results": results, "matched": matched, "integrity": integ, "curves": curves,
               "sampled_final_ids": [rows_final[i]["id"] for i in sample],
               "run_cost_usd": round(meter.cost_usd, 5), "project_total_usd": round(project_spent(), 5),
               "wall_s": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{label}.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    full = ROOT / "results/full"; full.mkdir(parents=True, exist_ok=True)   # quotes source text: kept local
    (full / f"{label}-rows.json").write_text(json.dumps({"a": rows_a, "c": rows_c, "final": rows_final}, ensure_ascii=False))
    dev._plot_curve(curves, {n: {"false_alarm_rate": results[n]["any confidence"]["false_alarm_rate"]["value"],
                                 "false_supported_rate": results[n]["any confidence"]["false_supported_rate"]["value"]} for n in arms})
    (ROOT / "results/dev-curve.png").rename(ROOT / f"results/{label}-curve.png")
    print(json.dumps({k: payload[k] for k in ("hashes", "judge_input_paths", "run_cost_usd", "project_total_usd")}, indent=1))


if __name__ == "__main__":
    main()
