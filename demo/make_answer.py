"""Get a real answer from Claude Haiku 5.5 for the README demo (one plain Messages call).

The prompt is recorded in demo/old-faithful/prompt.json and every attempt, kept or not, in
demo/old-faithful/attempts.jsonl. The kept answer is written to answer.txt exactly as returned.
Same cost guard as groundcheck.llm: exact input tokens from count_tokens + max_tokens, checked
against --max-cost and the project cap, and logged to usage/usage.jsonl.

  python demo/make_answer.py QUESTION_ID
"""
import json
import sys
import time
from pathlib import Path

from groundcheck.llm import LLM, PROJECT_CAP_USD, CostLimitExceeded, Meter, price, project_spent

DEMO = Path(__file__).resolve().parent / "old-faithful"
MODEL = "claude-haiku-5-5"
SYSTEM = "You answer visitors' questions about a national park using the web page provided. Be helpful and concise."
QUESTIONS = {
    "q1": "We're visiting Old Faithful next July with two kids. How often does it erupt and how tall does it get, "
          "where can we stay nearby, and what else is worth seeing in the area?",
    # q1 gave 38/38 checkable claims supported (attempts/q1/), so a second question was asked.
    "q2": "How did Old Faithful get its name, how hot is the water, and how does it compare to other famous "
          "geysers in Yellowstone?",
}
MAX_TOKENS = 4096   # 1024 ran out (adaptive thinking is on by default); see attempts.jsonl


def main():
    qid = sys.argv[1]
    page = (DEMO / "source/nps-old-faithful.txt").read_text()
    user = f'<page source="nps-old-faithful.txt">\n{page}\n</page>\n\n{QUESTIONS[qid]}'
    params = {"model": MODEL, "max_tokens": MAX_TOKENS, "system": SYSTEM, "messages": [{"role": "user", "content": user}]}
    (DEMO / "prompt.json").write_text(json.dumps({
        "model": MODEL, "max_tokens": MAX_TOKENS, "system": SYSTEM, "question_id": qid, "question": QUESTIONS[qid],
        "user_message": "<page source=\"nps-old-faithful.txt\">\\n{source/nps-old-faithful.txt}\\n</page>\\n\\n{question}",
        "other_params": "none set: thinking and effort are the model defaults"}, indent=1) + "\n")
    llm = LLM(model=MODEL, meter=Meter(max_cost=0.05, run_label="demo:answer"))
    n_in = llm.client.messages.count_tokens(model=MODEL, system=SYSTEM, messages=params["messages"]).input_tokens
    worst = price(MODEL, n_in, MAX_TOKENS)
    if worst > llm.meter.max_cost or project_spent() + worst > PROJECT_CAP_USD:
        raise CostLimitExceeded(f"next call could cost ${worst:.4f}")
    t0 = time.monotonic()
    resp = llm.client.messages.create(**params)
    latency = time.monotonic() - t0
    u = resp.usage
    usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "cache_read_input_tokens": u.cache_read_input_tokens or 0, "cache_creation_input_tokens": u.cache_creation_input_tokens or 0}
    cost = price(MODEL, u.input_tokens, u.output_tokens)
    llm._log("demo_answer", qid, usage, cost=cost, cached=False, latency=latency)
    text = "".join(b.text for b in resp.content if b.type == "text")
    with open(DEMO / "attempts.jsonl", "a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "question_id": qid,
                            "stop_reason": resp.stop_reason, "usage": usage, "cost_usd": round(cost, 6), "answer": text}) + "\n")
    if resp.stop_reason != "end_turn":
        sys.exit(f"stop_reason={resp.stop_reason}; not kept")
    (DEMO / "answer.txt").write_text(text)
    print(text)
    print(f"\n[cost ${cost:.5f}]", file=sys.stderr)


if __name__ == "__main__":
    main()
