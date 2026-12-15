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
from ragtruth import record  # noqa: E402

from groundcheck.llm import LLM, Meter, project_spent  # noqa: E402
from groundcheck.pipeline import BASELINE, Config, check  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/dev"
NOTE = ("Tuning set = all 150 dev responses (dev-tune 30 + dev-check 120, merged 2026-12-15 after "
        "dev-check had been scored once and read). These are tuning numbers, not held-out scores. "
        "Test (450) is untouched and is the only clean held-out score.")
SEED = 20261217
FINAL = Config()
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
    return m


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
    """Arm (a): replace each checkable claim's verdict with the plain full-source judge's verdict."""
    out = json.loads(json.dumps(rows))
    jobs = [(i, j, c["claim"]) for i, r in enumerate(out) for j, c in enumerate(r["report"]["claims"])
            if c["checkable"]]
    srcs = {r["id"]: record(r["id"])["sources"] for r in out}

    def one(job):
        i, j, claim = job
        return i, j, baseline.judge(claim, srcs[out[i]["id"]], llm)
    with ThreadPoolExecutor(workers) as ex:
        for i, j, v in ex.map(one, jobs):
            out[i]["report"]["claims"][j]["verdict"] = v
    return out


def write(name, payload):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"note": NOTE, "date": time.strftime("%Y-%m-%d"), **payload},
                                                indent=1, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["diagnose", "grid", "arms", "plot"])
    ap.add_argument("--max-cost", type=float, default=1.00)
    ap.add_argument("--anchor-window", default=None, help="for arms: 2, 4 or paragraph (default: Config())")
    ap.add_argument("--surname", choices=["on", "off"], default=None)
    a = ap.parse_args()
    if a.cmd == "plot":
        return _plot(json.loads((OUT / "grid.json").read_text())["grid"])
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
        arms = [{"arm": "(a) baseline: full source, no quotes, no verifier", **score(rows_a, "strict", ci=True),
                 "cost_if_uncached_usd": cost_a},
                {"arm": "(b) ours, verifier off", **score(rows_b, "strict", ci=True), "cost_if_uncached_usd": cost_c},
                {"arm": "(c) ours, full, strict", **score(rows_c, "strict", ci=True), "cost_if_uncached_usd": cost_c},
                {"arm": "(c) ours, full, lenient", **score(rows_c, "lenient", ci=True), "cost_if_uncached_usd": cost_c}]
        payload = {"config": asdict(cfg), "arms": arms, "compound_claims_resplit": compound,
                   "compound_examples": [c["claim"] for r in rows_c for c in r["report"]["claims"] if c["compound_resplit"]][:40],
                   "overturns": overturn_classes(rows_c)}
        full = ROOT / "results/full"; full.mkdir(parents=True, exist_ok=True)   # quotes source text: kept local
        (full / "dev-arms.json").write_text(json.dumps({"a": rows_a, "b": rows_b, "c": rows_c}, ensure_ascii=False))
    payload["run_cost_usd"] = round(meter.cost_usd, 5)
    payload["project_total_usd"] = round(project_spent(), 5)
    payload["wall_s"] = round(time.time() - t0, 1)
    write(a.cmd, payload)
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


if __name__ == "__main__":
    main()
