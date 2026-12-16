"""`make readme`: rewrite the results block in README.md (between the results markers) from
results/test/ only (test-results.json, cost-latency.json). Running it twice gives no diff."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start (make readme) -->", "<!-- results:end -->"
PLAN_COMMIT = "1812b8c9ebd51a300dfd38c517021827595863db"   # TEST_PLAN.md, committed alone before the run
ROWS = [("(a) plain baseline", "Plain LLM judge (one call, no quotes)"),
        ("(final)", "**groundcheck** (judge quotes, code verifies them)"),
        ("(c) old strict pipeline", "Original rule-based design (numbers, names, anchors, pronouns)")]
OPS = [("any confidence", "any"), ("confidence = 5", "= 5")]


def _ci(m, pct, exact=None):
    v, (lo, hi) = (m["value"] if exact is None else exact), m["ci95"]
    return f"{100 * v:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" if pct else f"{v:.3f} [{lo:.3f}, {hi:.3f}]"


def table(d: dict) -> str:
    out = ["| system | confidence needed for \"supported\" | span F1 ↑ | false-supported ↓ | false-alarm ↓ |",
           "|---|---|---|---|---|"]
    for key, label in ROWS:
        for op, oplabel in OPS:
            r = d["results"][key][op]
            fs = r["false_supported"] / r["gold_unsupported_claims"]   # from counts: the stored rates are rounded
            fa = r["false_alarms"] / r["gold_supported_claims"]
            out.append(f"| {label} | {oplabel} | {_ci(r['span_f1'], False)} | {_ci(r['false_supported_rate'], True, fs)} "
                       f"| {_ci(r['false_alarm_rate'], True, fa)} |")
    r = d["results"]["(final)"]["any confidence"]
    out += ["", f"RAGTruth test sample: {d['responses']} responses ({d['gold_positive_responses']} with a human-marked "
                f"hallucination), {d['checkable_claims']:,} checkable claims ({r['gold_unsupported_claims']} overlap a "
                f"marked hallucination). Run once on {d['date']}; 95% bootstrap intervals over responses (1,000 "
                f"resamples). False-supported: hallucinated claims called supported. False-alarm: correct claims not "
                f"called supported. Full numbers, including response-level scores and matched-point comparisons: "
                f"`results/test/test-results.json`."]
    return "\n".join(out)


def block(d: dict, cl: dict) -> str:
    g, a = cl["(final)"], cl["(a) plain baseline"]
    return "\n".join([
        table(d), "",
        f"Configuration, metrics and thresholds were fixed in TEST_PLAN.md before the run (commit "
        f"[`{PLAN_COMMIT[:7]}`](../../blob/{PLAN_COMMIT}/TEST_PLAN.md)).", "",
        f"Cost per 1,000 checkable claims (Claude Haiku 5.5, both including ${cl['splitting_cost_per_1000_claims_usd']:.3f} of "
        f"splitting): groundcheck ${g['cost_per_1000_claims_usd']:.3f}, plain judge ${a['cost_per_1000_claims_usd']:.3f}. "
        f"Median latency per claim check (uncached API call): groundcheck {g['median_judge_call_latency_s']:.2f} s, "
        f"plain judge {a['median_judge_call_latency_s']:.2f} s; splitting takes {cl['median_split_call_latency_s']:.2f} s "
        f"per answer (median). From `results/test/cost-latency.json`."])


def main():
    d = json.loads((ROOT / "results/test/test-results.json").read_text())
    cl = json.loads((ROOT / "results/test/cost-latency.json").read_text())
    readme = (ROOT / "README.md").read_text()
    a, b = readme.index(START) + len(START), readme.index(END)
    (ROOT / "README.md").write_text(readme[:a] + "\n" + block(d, cl) + "\n" + readme[b:])


if __name__ == "__main__":
    main()
