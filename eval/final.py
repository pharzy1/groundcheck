"""Deciding the final system, on merged dev (the tuning set; test untouched).

  rules      per-rule value on top of arm (b): claims each verifier rule refuses, the rule's
             precision (share gold-unsupported) with bootstrap CIs, compared with the baseline's
             marginal precision on its confidence curve at the same false-alarm rate
  integrity  quotes from the quoting baseline (baseline-v3) and from our judge before
             verification: not in the source / near-miss / wrong document, per 1,000 quotes
  armd       arm (d): quoting full-source baseline with a confidence threshold, plus only the rules
             passed with --rules, as overrides (refusal -> unsupported); curve and matched points

All arms share claim lists. Claim-level gold is projected from human spans (a claim is
gold-unsupported if its answer span overlaps one), so some "false alarms" may be real errors the
annotators did not mark.
"""
import argparse
import difflib
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline  # noqa: E402
import dev  # noqa: E402
import metrics as M  # noqa: E402
from ragtruth import record  # noqa: E402

from groundcheck.llm import LLM, Meter, project_spent  # noqa: E402
from groundcheck.normalize import normalize  # noqa: E402
from groundcheck.types import Quote  # noqa: E402
from groundcheck.verify import locate, verify  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/dev"
SEED = 20261219
NOTE = (dev.NOTE + " Dev has been tuned on heavily. Claim-level gold is projected from human spans. "
        "On reading, I disagreed with 18 of 88 judge-v5 'supported' calls in results/dev/judge-v5-review.json.")

RULES = {   # rule -> failure codes
    "quote_not_found": {"quote_not_found"},
    "quote_wrong_doc": {"quote_wrong_doc"},
    "no_quotes / quote_too_short / unknown_doc": {"no_quotes", "quote_too_short", "unknown_doc"},
    "number/date/percent/currency mismatch": {"entity_missing"},
    "name_missing": {"name_missing"},
    "anchor_too_far": {"anchor_too_far"},
    "anchor_not_found": {"anchor_not_found"},
    "pronoun backstop": {"unresolved_reference"},
    "judge_missing_parts": {"judge_missing_parts"},
    "min-evidence: evidence_too_short": {"evidence_too_short"},
    "min-evidence: evidence_off_topic": {"evidence_off_topic"},
}


def boot_ratio(groups, n=1000, seed=SEED):
    """groups: per response (numerator, denominator). Ratio of sums, 95% CI by response resampling."""
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        s = [groups[rng.randrange(len(groups))] for _ in groups]
        d = sum(x[1] for x in s)
        if d:
            vals.append(sum(x[0] for x in s) / d)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)] if vals else None


def rule_table(rows, base_rows):
    cl = M.checkable_claims(rows)
    n_gu = sum(g for _, _, g in cl)
    n_gs = len(cl) - n_gu
    op_fa = M.claim_metrics(rows, "strict")["false_alarm_rate"]   # arm (b)'s own false-alarm rate is the same claims
    marg = baseline_marginal(base_rows, op_b_fa(rows))
    out = []
    for name, codes in RULES.items():
        per = {}
        ex = []
        for i, c, g in cl:
            if c["judge_verdict"] == "supported" and codes & {f["code"] for f in c["failures"]}:
                a, b = per.get(i, (0, 0))
                per[i] = (a + g, b + 1)
                ex.append((rows[i]["id"], c, g))
        refused = sum(b for _, b in per.values())
        gu = sum(a for a, _ in per.values())
        groups = [per.get(i, (0, 0)) for i in range(len(rows))]
        rng = random.Random(SEED)
        rng.shuffle(ex)
        out.append({"rule": name, "refuses": refused, "gold_unsupported": gu,
                    "precision": round(gu / refused, 3) if refused else None, "precision_ci95": boot_ratio(groups),
                    "delta_false_supported_rate": round(-gu / n_gu, 4), "delta_false_alarm_rate": round((refused - gu) / n_gs, 4),
                    "baseline_marginal_precision": marg["precision"],
                    "worth_it": bool(refused) and gu / refused > marg["precision"],
                    "examples": [{"record": rid, "claim": c["claim"], "gold_unsupported": g,
                                  "codes": sorted({f["code"] for f in c["failures"]})} for rid, c, g in ex[:5]],
                    "_messages": [[f["message"][:220] for f in c["failures"] if f["code"] in codes][:1] for _, c, _ in ex[:5]]})
    return out, marg, op_fa


def op_b_fa(rows_c):
    """Arm (b)'s operating false-alarm rate: judge verdicts as-is on the same claims."""
    cl = M.checkable_claims(rows_c)
    gs = [c for _, c, g in cl if not g]
    return sum(c["judge_verdict"] != "supported" for c in gs) / len(gs)


def baseline_marginal(base_rows, fa_target):
    """Marginal precision of the baseline's confidence threshold where its curve passes fa_target:
    the claims refused by the next threshold step (score == t), share gold-unsupported."""
    items = [(i, s, g) for i, s, g in M.items_for(base_rows, "a", "strict")]
    gs = [s for _, s, g in items if not g]
    t_star = None
    for t in M.THRESHOLDS:
        if sum(s < t + 1 for s in gs) / len(gs) >= fa_target:
            t_star = t
            break
    step = [(i, g) for i, s, g in items if s == t_star]
    per = {}
    for i, g in step:
        a, b = per.get(i, (0, 0))
        per[i] = (a + g, b + 1)
    groups = [per.get(i, (0, 0)) for i in range(len(base_rows))]
    gu = sum(g for _, g in step)
    steps = []
    for t in M.THRESHOLDS[:-1]:
        s_t = [g for _, s, g in items if s == t]
        if s_t:
            steps.append({"t": t, "claims_refused_by_step": len(s_t), "gold_unsupported": sum(s_t),
                          "precision": round(sum(s_t) / len(s_t), 3),
                          "fa_before": round(sum(s < t for s in gs) / len(gs), 3), "fa_after": round(sum(s < t + 1 for s in gs) / len(gs), 3)})
    return {"at_false_alarm_rate": round(fa_target, 3), "step_t": t_star, "claims": len(step), "gold_unsupported": gu,
            "precision": round(gu / len(step), 3) if step else None, "precision_ci95": boot_ratio(groups), "all_steps": steps}


# --- evidence integrity -----------------------------------------------------------------------

_W = re.compile(r"\w+")
_D = re.compile(r"\d")


def classify_quote(q, sources):
    """ok | wrong_doc | near_miss_numbers | near_miss_words | not_in_source."""
    by_id = {s.id: s for s in sources}
    src = by_id.get(q["doc_id"])
    if src is not None and locate(q["text"], src):
        return "ok", None
    for s in sources:
        if s.id != q["doc_id"] and locate(q["text"], s):
            return "wrong_doc", s.id
    qt = _W.findall(normalize(q["text"]).text)
    if len(qt) < 3:
        return "not_in_source", None
    best, where = 0.0, None
    for s in sources:
        dt = _W.findall(normalize(s.text).text)
        n = len(qt)
        for k in range(0, max(1, len(dt) - n + 1)):
            w = dt[k:k + n]
            if not set(w) & set(qt[:3] + qt[-3:]):
                continue
            r = difflib.SequenceMatcher(None, qt, w, autojunk=False).ratio()
            if r > best:
                best, where = r, " ".join(w)
    if best >= 0.8:
        qn = [t for t in qt if _D.search(t)]
        wn = [t for t in where.split() if _D.search(t)]
        return ("near_miss_numbers" if qn != wn else "near_miss_words"), where
    return "not_in_source", None


def integrity(rows, field, n=1000):
    """rows: per response list of quotes ({doc_id, text}) + sources. Rates per 1,000 quotes."""
    per, ex = [], []
    for r in rows:
        srcs = record(r["id"])["sources"]
        counts = {}
        for c in r["report"]["claims"]:
            for q in c.get(field) or []:
                k, w = classify_quote(q, srcs)
                counts[k] = counts.get(k, 0) + 1
                if k in ("not_in_source", "near_miss_numbers", "near_miss_words"):
                    ex.append({"record": r["id"], "kind": k, "quote": q["text"][:240], "closest_source_text": (w or "")[:240]})
        per.append(counts)
    kinds = ["ok", "wrong_doc", "near_miss_numbers", "near_miss_words", "not_in_source"]
    total = sum(sum(c.values()) for c in per)
    out = {"quotes": total}
    for k in kinds:
        groups = [(c.get(k, 0), sum(c.values())) for c in per]
        ci = boot_ratio(groups, n)
        out[k] = {"count": sum(g[0] for g in groups), "per_1000": round(1000 * sum(g[0] for g in groups) / total, 1),
                  "per_1000_ci95": [round(1000 * x, 1) for x in ci] if ci else None}
    rng = random.Random(SEED)
    rng.shuffle(ex)
    return out, ex[:10]


# --- arm (d) ------------------------------------------------------------------------------------

def quoting_baseline(rows_c, llm, workers=6):
    jobs = [(i, j, c["claim"]) for i, r in enumerate(rows_c) for j, c in enumerate(r["report"]["claims"]) if c["checkable"]]
    srcs = {r["id"]: record(r["id"])["sources"] for r in rows_c}

    def one(job):
        i, j, claim = job
        return i, j, baseline.judge_quoting(claim, srcs[rows_c[i]["id"]], llm)
    res = {}
    with ThreadPoolExecutor(workers) as ex:
        for i, j, v in ex.map(one, jobs):
            res[(i, j)] = v
    return res, srcs


def arm_d(rows_c, qb, srcs, rule_codes):
    """Copy of arm (c)'s claims with the quoting baseline's verdicts; refusals by `rule_codes` only."""
    out = json.loads(json.dumps(rows_c))
    for i, r in enumerate(out):
        by_id = {s.id: s for s in srcs[r["id"]]}
        for j, c in enumerate(r["report"]["claims"]):
            if not c["checkable"]:
                continue
            v = qb[(i, j)]
            c["judge_verdict"], c["judge_confidence"], c["judge_quotes"] = v["verdict"], v["confidence"], v["quotes"]
            c["verdict"], c["failures"] = v["verdict"], []
            if v["verdict"] == "supported":
                res = verify(c["claim"], "supported", [Quote(q["doc_id"], q["text"]) for q in v["quotes"]], by_id,
                             anchors=[], acronyms=True, anchor_window=4, surname_rule=True)
                c["failures"] = [{"code": f.code, "message": f.message} for f in res.failures]
                if rule_codes & {f.code for f in res.failures}:
                    c["verdict"] = "unsupported"
    return out


def matched(rows_ours, arm, pol, rows_base, targets):
    return [M.paired_bootstrap(rows_ours, arm, pol, rows_base, fa) for fa in targets]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["all"])
    ap.add_argument("--max-cost", type=float, default=0.8)
    a = ap.parse_args()
    meter = Meter(max_cost=a.max_cost, run_label="dev:final")
    llm = LLM(meter=meter)
    t0 = time.time()

    rows_c = dev.run(dev.FINAL, dev.ids("dev"), llm)          # from cache; keeps raw judge quotes
    rows_a = json.loads((ROOT / "results/full/dev-arms-v5.json").read_text())["a"]
    assert [len(r["report"]["claims"]) for r in rows_a] == [len(r["report"]["claims"]) for r in rows_c]
    for ra, rc in zip(rows_a, rows_c):   # same claims as arm (a) in arms-v5
        assert [c["claim"] for c in ra["report"]["claims"]] == [c["claim"] for c in rc["report"]["claims"]]
    rows_b = json.loads(json.dumps(rows_c))
    for r in rows_b:
        for c in r["report"]["claims"]:
            c["verdict"] = c["judge_verdict"]

    # 1. per-rule value
    table, marg, _ = rule_table(rows_c, rows_a)
    worth = set().union(*[RULES[r["rule"]] for r in table if r["worth_it"]]) if any(r["worth_it"] for r in table) else set()

    # 3. quoting baseline + integrity
    qb, srcs = quoting_baseline(rows_c, llm)
    rows_qb = json.loads(json.dumps(rows_c))
    for i, r in enumerate(rows_qb):
        for j, c in enumerate(r["report"]["claims"]):
            c["qb_quotes"] = qb[(i, j)]["quotes"] if c["checkable"] else []
    integ_base, ex_base = integrity(rows_qb, "qb_quotes")
    integ_ours, ex_ours = integrity(rows_c, "judge_quotes")

    # 2. arm (d): base (no rules), with worth-it rules; plus the rules on top of the quoting baseline
    rows_d0 = arm_d(rows_c, qb, srcs, set())
    rows_d = arm_d(rows_c, qb, srcs, worth)
    table_d0, marg_d0, _ = rule_table(rows_d0, rows_d0)
    arms = {"(a) baseline": (rows_a, "a", "strict"), "(b) verifier off": (rows_b, "b", "strict"),
            "(c) strict": (rows_c, "c", "strict"), "(c) lenient": (rows_c, "c", "lenient"),
            "(d0) quoting baseline, no rules": (rows_d0, "a", "strict"), "(d) quoting baseline + worth-it rules": (rows_d, "c", "strict")}
    curves, ops, scores = {}, {}, {}
    for name, (rows, arm, pol) in arms.items():
        items = [(s, g) for _, s, g in M.items_for(rows, arm, pol)]
        curves[name] = [{"t": t, "false_alarm_rate": round(fa, 4), "false_supported_rate": round(fs, 4)}
                        for t, fa, fs in M.curve_points(items)]
        cm = M.claim_metrics(rows, pol)
        ops[name] = {"false_alarm_rate": cm["false_alarm_rate"], "false_supported_rate": cm["false_supported_rate"]}
        scores[name] = {"span": M.span_prf(rows, pol), "claim": cm, "response": dev.score(rows, pol)["response"]}
    fa_a, fa_d, fa_d0 = (ops[k]["false_alarm_rate"] for k in ("(a) baseline", "(d) quoting baseline + worth-it rules",
                                                              "(d0) quoting baseline, no rules"))
    targets = sorted({fa_a, fa_d, round((fa_a + fa_d) / 2, 3)})
    match = {"(d) vs (a)": matched(rows_d, "c", "strict", rows_a, targets),
             "(d0) vs (a)": matched(rows_d0, "a", "strict", rows_a, sorted({fa_a, fa_d0}))}

    strip = lambda t: [{k: v for k, v in r.items() if k != "_messages"} for r in t]   # noqa: E731 (no source text in repo)
    payload = {"note": NOTE, "date": time.strftime("%Y-%m-%d"),
               "rules_on_top_of_b": {"arm_b_false_alarm_rate": round(op_b_fa(rows_c), 3), "baseline_marginal": marg,
                                     "table": strip(table)},
               "worth_it_codes": sorted(worth),
               "rules_on_top_of_quoting_baseline": {"baseline_marginal": marg_d0, "table": strip(table_d0)},
               "integrity": {"quoting_baseline_v3": integ_base, "our_judge_v5_before_verification": integ_ours},
               "arms": scores, "operating_points": ops, "matched": match, "curves": curves,
               "run_cost_usd": round(meter.cost_usd, 5), "project_total_usd": round(project_spent(), 5),
               "wall_s": round(time.time() - t0, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "final-decision.json").write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    local = {"rule_messages": {r["rule"]: r["_messages"] for r in table}, "integrity_examples": {"baseline_v3": ex_base, "ours_v5": ex_ours}}
    (ROOT / "results/full/final-decision-examples.json").write_text(json.dumps(local, indent=1, ensure_ascii=False))
    (ROOT / "results/full/dev-arm-d.json").write_text(json.dumps({"d0": rows_d0, "d": rows_d}, ensure_ascii=False))
    _plot(curves, ops)
    print(json.dumps({k: payload[k] for k in ("worth_it_codes", "operating_points", "matched", "run_cost_usd", "project_total_usd")}, indent=1))


def _plot(curves, ops):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.8, 5.0), dpi=150)
    colors = {"(a) baseline": "#555555", "(b) verifier off": "#e09f3e", "(c) strict": "#2a6f97", "(c) lenient": "#c1121f",
              "(d0) quoting baseline, no rules": "#8ab17d", "(d) quoting baseline + worth-it rules": "#2a9d8f"}
    for name, pts in curves.items():
        ax.plot([p["false_alarm_rate"] for p in pts], [p["false_supported_rate"] for p in pts], "-o", ms=3, lw=1.6 if "(d)" in name else 1.1,
                color=colors[name], label=name, ls="--" if "d0" in name else "-")
        ax.scatter([ops[name]["false_alarm_rate"]], [ops[name]["false_supported_rate"]], s=90, facecolors="none",
                   edgecolors=colors[name], linewidths=1.6)
    ax.set_xlabel("claim-level false-alarm rate (gold-supported claims not called supported)")
    ax.set_ylabel("false-supported rate (gold-unsupported claims called supported)")
    ax.set_title("Confidence sweep, merged dev (150, tuned on); circles = operating points", fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "results/dev-curve-final.png")


if __name__ == "__main__":
    main()
