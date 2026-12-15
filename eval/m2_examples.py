"""Milestone 2: run the full pipeline on 5 dev responses and print everything.

Selection rule, fixed before running: the first 3 Summary and the first 2 QA responses of the dev
split, in eval/split.json order. Not a measurement; 5 responses say nothing about accuracy. Runs the Milestone 2 config (BASELINE).
"""
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ragtruth import record  # noqa: E402

from groundcheck.llm import LLM, Meter, project_spent  # noqa: E402
from groundcheck.pipeline import BASELINE, check  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main(max_cost=0.50):
    split = json.loads((ROOT / "eval/split.json").read_text())
    recs = [record(i) for i in split["dev"]]
    chosen = [r for r in recs if r["task"] == "Summary"][:3] + [r for r in recs if r["task"] == "QA"][:2]
    meter = Meter(max_cost=max_cost, run_label="m2-examples")
    llm = LLM(meter=meter)
    out = []
    for r in chosen:
        before = meter.cost_usd
        t0 = time.monotonic()
        rep = check(r["answer"], r["sources"], llm=llm, config=BASELINE)
        d = rep.to_dict()
        d.update(record_id=r["id"], task=r["task"], generator=r["model"], gold=r["gold"],
                 wall_s=round(time.monotonic() - t0, 2), cost_usd=round(meter.cost_usd - before, 6),
                 project_total_usd=round(project_spent(), 6))
        out.append(d)
        show(d)
    path = ROOT / f"results/m2-examples-{time.strftime('%Y-%m-%d')}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(f"\nTOTAL this run: {json.dumps(meter.summary())}")
    if meter.latencies:
        print(f"median uncached call latency: {statistics.median(meter.latencies):.2f}s")
    print(f"wrote {path.relative_to(ROOT)}")


def show(d):
    print("=" * 100)
    print(f"record {d['record_id']}  task={d['task']}  generator={d['generator']}  sources={[s['id'] for s in d['sources']]}")
    print(f"human-labelled hallucination spans: {len(d['gold'])}")
    for g in d["gold"]:
        print(f"   gold [{g['start']}:{g['end']}] {g['label_type']}: {g['text'][:110]!r}")
    for i, c in enumerate(d["claims"], 1):
        overlaps = any(a < g["end"] and g["start"] < b for a, b in c["spans"] for g in d["gold"])
        flag = "" if c["verdict"] == c["judge_verdict"] else f"  (judge said {c['judge_verdict']})"
        print(f"\n [{i}] {c['verdict'].upper()}{flag}   answer{c['spans']}"
              f"{'   <-- overlaps a gold span' if overlaps else ''}")
        print(f"     claim:  {c['claim']}")
        print(f"     reason: {c['reason']}")
        for e in c["evidence"]:
            print(f"     quote:  {e['doc_id']}[{e['start']}:{e['end']}] {e['text'][:160]!r}")
        for f in c["failures"]:
            print(f"     FAIL {f['code']}: {f['message'][:160]}")
    for x in d["dropped_claims"]:
        print(f"\n DROPPED (span not in answer): {x['claim']!r}")
    print(f"\n counts: {d['counts']}")
    u = d["usage"]
    print(f" this response: ${d['cost_usd']:.5f}   run so far: {u['calls']} calls, {u['input_tokens']} in / "
          f"{u['output_tokens']} out tokens, ${u['cost_usd']:.5f}   project total: ${d['project_total_usd']:.5f} of ${u['project_cap_usd']:.2f}"
          f"   wall {d['wall_s']}s")


if __name__ == "__main__":
    main()
