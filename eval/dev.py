"""Evaluation on the merged dev set (all 150 dev responses).

Tuning-set note (2026-12-15): dev was first split into dev-tune (30) and dev-check (120). dev-check
was scored once (results/dev-check/final.json) and its outputs were then read, so it no longer gives
a clean score. From here on all 150 dev responses are one tuning set ("dev"). Test (450) is untouched
and is the only clean held-out score.

Two policies for the "unverified" verdict (judge said supported; only soft checks failed):
  strict   unverified counts as flagged (not grounded)
  lenient  unverified counts as not flagged
false-supported (of claims overlapping a human span): strict counts "supported"; lenient counts
"supported" or "unverified".

Subcommands:
  diagnose  arm (b) verifier off on dev-tune and dev-check separately (pre-compound config), plus
            overturns per claim by failure class
  grid      anchor window (2, 4, paragraph) x surname rule (off, on) on merged dev; PNG plot
  arms      (a) baseline, (b) verifier off, (c) full strict, (c) full lenient on merged dev, with
            bootstrap 95% CIs (1,000 resamples by response, seed 20261217)
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline  # noqa: E402
import metrics as M  # noqa: E402
from ragtruth import record  # noqa: E402

from groundcheck.llm import LLM, Meter, project_spent  # noqa: E402
from groundcheck.pipeline import BASELINE, Config, check  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/dev"
NOTE = ("Tuning set = all 150 dev responses (dev-tune 30 + dev-check 120, merged 2026-12-15 after "
        "dev-check had been scored once and read). These are tuning numbers, not held-out scores. "
        "Test (450) is untouched and is the only clean held-out score.")
SEED = 20261217
# The dev-tuning pipeline (judge-v5 + all rules). Since 2026-12-16 verify() has no "unverified"
# verdict, so regenerating the lenient-policy numbers from this code gives the strict ones; the
# committed results/dev/*.json files are the record of those runs.
FINAL = Config(judge_prompt="judge-v5", verdict_rules=True)
PRE_COMPOUND = replace(Config(), compound_resplit=False, anchor_window=2, surname_rule=False)   # scored on dev-check

SOFT = {"name_missing": "names", "anchor_too_far": "anchors", "anchor_not_found": "anchors",
        "unresolved_reference": "pronouns"}
CLASS = {**SOFT, "entity_missing": "numbers/dates", "judge_missing_parts": "missing parts",
         "quote_not_found": "quote", "quote_wrong_doc": "quote", "quote_too_short": "quote",
         "no_quotes": "quote", "unknown_doc": "quote", "evidence_too_short": "evidence",
         "evidence_off_topic": "evidence", "not_checkable_not_allowed": "other", "invalid_verdict": "other"}


def ids(which):
    d = json.loads((ROOT / "eval/dev_tune.json").read_text())
    return {"dev-tune": d["dev_tune"], "dev-check": d["dev_check"], "dev": d["dev_tune"] + d["dev_check"]}[which]


def run(config, rids, llm, workers=6):
    def one(rid):
        rec = record(rid)
        rep = check(rec["answer"], rec["sources"], config=config, llm=llm).to_dict()
        return {"id": rid, "task": rec["task"], "gold": rec["gold"], "report": rep}
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, rids))


def overlaps(spans, g):
    return any(s < g["end"] and g["start"] < e for s, e in spans)


def flagged(verdict, policy):
    return verdict in ("unsupported", "contradicted") or (policy == "strict" and verdict == "unverified")


def prf(rows, policy):
    tp = fp = fn = 0
    for r in rows:
        pos = bool(r["gold"])
        pred = any(flagged(c["verdict"], policy) for c in r["report"]["claims"])
        tp += pos and pred; fp += (not pos) and pred; fn += pos and not pred
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return p, rc, (2 * p * rc / (p + rc) if p + rc else 0.0), tp + fp


def bootstrap(rows, policy, n=1000):
    rng = random.Random(SEED)
    stats = [prf([rows[rng.randrange(len(rows))] for _ in rows], policy)[:3] for _ in range(n)]
    out = {}
    for i, k in enumerate(("precision", "recall", "f1")):
        v = sorted(s[i] for s in stats)
        out[k] = [round(v[int(0.025 * n)], 3), round(v[int(0.975 * n) - 1], 3)]
    return out


def score(rows, policy, ci=False):
    p, rc, f1, n_flag = prf(rows, policy)
    gold_claims = [c for r in rows for c in r["report"]["claims"] if any(overlaps(c["spans"], g) for g in r["gold"])]
    ok = ("supported",) if policy == "strict" else ("supported", "unverified")
    fs = sum(c["verdict"] in ok for c in gold_claims)
    claims = [c for r in rows for c in r["report"]["claims"]]
    checkable = [c for c in claims if c["verdict"] != "not_checkable"]
    missed = 0
    for r in rows:
        for g in r["gold"]:
            over = [c for c in r["report"]["claims"] if overlaps(c["spans"], g)]
            missed += not any(flagged(c["verdict"], policy) for c in over)
    m = {"policy": policy, "responses": len(rows), "gold_positive": sum(bool(r["gold"]) for r in rows),
         "flagged_responses": n_flag, "precision": round(p, 3), "recall": round(rc, 3), "f1": round(f1, 3),
         "gold_unsupported_claims": len(gold_claims), "false_supported": fs,
         "false_supported_rate": round(fs / len(gold_claims), 3) if gold_claims else None,
         "gold_spans": sum(len(r["gold"]) for r in rows), "gold_spans_missed": missed,
         "claims": len(claims), "checkable_claims": len(checkable),
         "supported": sum(c["verdict"] == "supported" for c in claims),
         "unverified": sum(c["verdict"] == "unverified" for c in claims),
         "unverified_rate": round(sum(c["verdict"] == "unverified" for c in checkable) / len(checkable), 3) if checkable else None}
    if ci:
        m["ci95"] = bootstrap(rows, policy)
    # primary metrics (eval/metrics.py); response-level above is secondary
    return {"policy": policy, "span": M.span_prf(rows, policy), "claim": M.claim_metrics(rows, policy),
            "response": m}


def overturn_classes(rows):
    """Per claim: of claims the judge called supported/contradicted whose final verdict differs,
    which failure classes caused it (one class only, or several)."""
    out, n = {}, 0
    for r in rows:
        for c in r["report"]["claims"]:
            if c["judge_verdict"] in ("supported", "contradicted") and c["verdict"] != c["judge_verdict"]:
                n += 1
                cls = sorted({CLASS.get(f["code"], "other") for f in c["failures"]})
                key = cls[0] + " only" if len(cls) == 1 else "several: " + " + ".join(cls)
                out[key] = out.get(key, 0) + 1
    several = sum(v for k, v in out.items() if k.startswith("several"))
    top = dict(sorted(((k, v) for k, v in out.items() if not k.startswith("several")), key=lambda kv: -kv[1]))
    return {"overturned_claims": n, "single_class": top, "several_total": several,
            "several": dict(sorted(((k, v) for k, v in out.items() if k.startswith("several")), key=lambda kv: -kv[1]))}


def baseline_rows(rows, llm, workers=6):
    """Arm (a): replace each checkable claim's verdict with the plain full-source judge's verdict
    (and confidence). Same claims as arm (c)."""
    out = json.loads(json.dumps(rows))
    jobs = [(i, j, c["claim"]) for i, r in enumerate(out) for j, c in enumerate(r["report"]["claims"])
            if c["checkable"]]
    srcs = {r["id"]: record(r["id"])["sources"] for r in out}

    def one(job):
        i, j, claim = job
        return i, j, baseline.judge(claim, srcs[out[i]["id"]], llm)
    with ThreadPoolExecutor(workers) as ex:
        for i, j, v in ex.map(one, jobs):
            c = out[i]["report"]["claims"][j]
            c["verdict"] = c["judge_verdict"] = v["verdict"]
            c["judge_confidence"] = v["confidence"]
            c["failures"] = []
    return out


def curves_and_matches(rows_a, rows_b, rows_c):
    arms = {"(a) baseline": (rows_a, "a", "strict"), "(b) verifier off": (rows_b, "b", "strict"),
            "(c) strict": (rows_c, "c", "strict"), "(c) lenient": (rows_c, "c", "lenient")}
    curves, ops = {}, {}
    for name, (rows, arm, pol) in arms.items():
        items = [(s, g) for _, s, g in M.items_for(rows, arm, pol)]
        curves[name] = [{"t": t, "false_alarm_rate": round(fa, 4), "false_supported_rate": round(fs, 4)}
                        for t, fa, fs in M.curve_points(items)]
        op = M.claim_metrics(rows, pol)
        ops[name] = {"false_alarm_rate": op["false_alarm_rate"], "false_supported_rate": op["false_supported_rate"]}
    # matched points: each of our arms' own operating false-alarm rate, plus the baseline's
    matches = {}
    for name, (rows, arm, pol) in arms.items():
        if arm == "a":
            continue
        targets = sorted({ops[name]["false_alarm_rate"], ops["(a) baseline"]["false_alarm_rate"],
                          round((ops[name]["false_alarm_rate"] + ops["(a) baseline"]["false_alarm_rate"]) / 2, 3)})
        matches[name] = [M.paired_bootstrap(rows, arm, pol, rows_a, fa) for fa in targets]
    return curves, ops, matches


def write(name, payload):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"note": NOTE, "date": time.strftime("%Y-%m-%d"), **payload},
                                                indent=1, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["diagnose", "grid", "arms", "plot", "rescore-v4"])
    ap.add_argument("--max-cost", type=float, default=1.00)
    ap.add_argument("--anchor-window", default=None, help="for arms: 2, 4 or paragraph (default: Config())")
    ap.add_argument("--surname", choices=["on", "off"], default=None)
    a = ap.parse_args()
    if a.cmd == "plot":
        return _plot(json.loads((OUT / "grid.json").read_text())["grid"])
    if a.cmd == "rescore-v4":   # new metrics on the committed judge-v4 arms (no API calls)
        d = json.loads((ROOT / "results/full/dev-arms.json").read_text())
        for r in d["a"]:
            for c in r["report"]["claims"]:
                if c["checkable"]:
                    c["judge_verdict"], c["failures"] = c["verdict"], []
        arms = [{"arm": "(a) baseline-v1", **score(d["a"], "strict")}, {"arm": "(b) judge-v4, verifier off", **score(d["b"], "strict")},
                {"arm": "(c) judge-v4, strict", **score(d["c"], "strict")}, {"arm": "(c) judge-v4, lenient", **score(d["c"], "lenient")}]
        write("arms-v4-new-metrics", {"source": "results/full/dev-arms.json (judge-v4 run of results/dev/arms.json)", "arms": arms})
        return print(json.dumps(arms, indent=1)[:5000])
    meter = Meter(max_cost=a.max_cost, run_label=f"dev:{a.cmd}")
    llm = LLM(meter=meter)
    t0 = time.time()

    if a.cmd == "diagnose":
        res = {}
        for s in ("dev-tune", "dev-check"):
            rows = run(PRE_COMPOUND, ids(s), llm)
            off = run(replace(PRE_COMPOUND, verifier=False), ids(s), llm)
            res[s] = {"verifier_off": score(off, "strict"), "verifier_on_strict": score(rows, "strict"),
                      "verifier_on_lenient": score(rows, "lenient"), "overturns": overturn_classes(rows)}
        res["config"] = asdict(PRE_COMPOUND)
        payload = res
    elif a.cmd == "grid":
        res = []
        for w in (2, 4, "paragraph"):
            for sur in (False, True):
                cfg = replace(FINAL, anchor_window=w, surname_rule=sur)
                rows = run(cfg, ids("dev"), llm)
                for pol in ("strict", "lenient"):
                    res.append({"anchor_window": w, "surname_rule": sur, **score(rows, pol),
                                "overturns": overturn_classes(rows) if pol == "strict" else None})
        payload = {"config": asdict(FINAL), "grid": res}
        _plot(res)
    else:
        cfg = FINAL
        if a.anchor_window:
            cfg = replace(cfg, anchor_window=int(a.anchor_window) if a.anchor_window.isdigit() else a.anchor_window)
        if a.surname:
            cfg = replace(cfg, surname_rule=a.surname == "on")
        before = meter.cost_if_uncached_usd
        rows_c = run(cfg, ids("dev"), llm)
        cost_c = round(meter.cost_if_uncached_usd - before, 5)   # same calls serve arm (b)
        rows_b = run(replace(cfg, verifier=False), ids("dev"), llm)
        before = meter.cost_if_uncached_usd
        rows_a = baseline_rows(rows_c, llm)
        cost_a = round(meter.cost_if_uncached_usd - before, 5)
        compound = sum(r["report"]["counts"]["compound_claims_resplit"] for r in rows_c)
        curves, ops, matches = curves_and_matches(rows_a, rows_b, rows_c)
        arms = [{"arm": "(a) baseline: full source, no quotes, no verifier", **score(rows_a, "strict", ci=True),
                 "cost_if_uncached_usd": cost_a},
                {"arm": "(b) ours, verifier off", **score(rows_b, "strict", ci=True), "cost_if_uncached_usd": cost_c},
                {"arm": "(c) ours, full, strict", **score(rows_c, "strict", ci=True), "cost_if_uncached_usd": cost_c},
                {"arm": "(c) ours, full, lenient", **score(rows_c, "lenient", ci=True), "cost_if_uncached_usd": cost_c}]
        paths = {}
        for r in rows_c:
            paths[r["report"]["counts"]["judge_input"]] = paths.get(r["report"]["counts"]["judge_input"], 0) + 1
        payload = {"config": asdict(cfg), "arms": arms, "operating_points": ops, "matched": matches, "curves": curves,
                   "judge_input_paths": paths, "compound_claims_resplit": compound,
                   "dangling_pronoun_claims": sum(r["report"]["counts"]["dangling_pronoun"] for r in rows_c),
                   "compound_examples": [c["claim"] for r in rows_c for c in r["report"]["claims"] if c["compound_resplit"]][:40],
                   "overturns": overturn_classes(rows_c)}
        full = ROOT / "results/full"; full.mkdir(parents=True, exist_ok=True)   # quotes source text: kept local
        (full / "dev-arms-v5.json").write_text(json.dumps({"a": rows_a, "b": rows_b, "c": rows_c}, ensure_ascii=False))
        _plot_curve(curves, ops)
    payload["run_cost_usd"] = round(meter.cost_usd, 5)
    payload["project_total_usd"] = round(project_spent(), 5)
    payload["wall_s"] = round(time.time() - t0, 1)
    write("arms-v5" if a.cmd == "arms" else a.cmd, payload)
    print(json.dumps(payload, indent=1)[:6000])


def _plot(res):
    """Precision vs false-supported: the six anchor/surname settings (both policies), plus the arms
    from arms.json if it exists. Writes results/dev-grid.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    style = {"strict": ("#2a6f97", "o"), "lenient": ("#c1121f", "s")}
    for pol in ("strict", "lenient"):
        pts = [r for r in res if r["policy"] == pol]
        ax.scatter([r["false_supported_rate"] for r in pts], [r["precision"] for r in pts], c=style[pol][0],
                   marker=style[pol][1], alpha=0.6, label=f"{pol} (unverified {'flagged' if pol == 'strict' else 'not flagged'})")
        ax2.scatter([r["unverified_rate"] for r in pts], [r["supported"] for r in pts], c=style[pol][0], marker=style[pol][1])
        if pol == "strict":
            for r in pts:
                ax2.annotate(f"w={r['anchor_window']}{' +surname' if r['surname_rule'] else ''}",
                             (r["unverified_rate"], r["supported"]), fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax.annotate("all 6 anchor/surname settings\n(identical response precision)", (0.055, 0.323), fontsize=7,
                xytext=(0.09, 0.27), arrowprops={"arrowstyle": "-", "lw": 0.6})
    arms_path = OUT / "arms.json"
    if arms_path.exists():
        for r in json.loads(arms_path.read_text())["arms"]:
            if "verifier off" in r["arm"] or "baseline" in r["arm"]:
                ax.scatter(r["false_supported_rate"], r["precision"], c="#555", marker="^")
                ax.annotate(r["arm"].split(":")[0], (r["false_supported_rate"], r["precision"]), fontsize=7,
                            xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("false-supported rate (claims overlapping a human span)")
    ax.set_ylabel("response-level precision")
    ax.set_title("Precision vs false-supported, merged dev (150)", fontsize=10)
    ax.set_xlim(0, 0.25); ax.set_ylim(0.2, 0.6)
    ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="upper left")
    ax2.set_xlabel("unverified rate (of checkable claims)")
    ax2.set_ylabel("claims ending supported")
    ax2.set_title("Where the settings differ: claim level", fontsize=10)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "results/dev-grid.png")


STYLE = [("#000000", "o", "-"), ("#0072B2", "s", "--"), ("#D55E00", "^", ":"), ("#009E73", "D", "-.")]   # Okabe-Ito + marker + dash


def _plot_curve(curves, ops, title="Confidence sweep, merged dev (150); circles = current operating points",
                out=None):
    """One curve per arm. Arms get colour, marker and dash in turn, so they stay apart in grayscale
    (fixes the KeyError the test run hit when arm names were not in a fixed colour table)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.6, 4.8), dpi=150)
    for (name, pts), (color, marker, dash) in zip(curves.items(), STYLE * 2):
        xs = [p["false_alarm_rate"] for p in pts]; ys = [p["false_supported_rate"] for p in pts]
        ax.plot(xs, ys, linestyle=dash, marker=marker, ms=4, lw=1.3, color=color, label=name)
        op = ops[name]
        ax.scatter([op["false_alarm_rate"]], [op["false_supported_rate"]], s=110, facecolors="none",
                   edgecolors=color, linewidths=1.6)
    ax.set_xlabel("claim-level false-alarm rate (gold-supported claims not called supported)")
    ax.set_ylabel("false-supported rate (gold-unsupported claims called supported)")
    ax.set_title(title, fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out or ROOT / "results/dev-curve.png")

if __name__ == "__main__":
    main()
