"""Load RAGTruth records (downloaded by eval/data.py) as (answer, sources, gold spans)."""
import json
import re
from functools import lru_cache
from pathlib import Path

from groundcheck.types import Source

DATA = Path(__file__).resolve().parents[1] / "data/ragtruth"


@lru_cache(maxsize=1)
def _load():
    resp = {r["id"]: r for r in map(json.loads, open(DATA / "response.jsonl"))}
    src = {s["source_id"]: s for s in map(json.loads, open(DATA / "source_info.jsonl"))}
    return resp, src


def record(rid: str) -> dict:
    resp, src = _load()
    r = resp[rid]
    s = src[r["source_id"]]
    si = s["source_info"]
    if s["task_type"] == "Summary":
        sources = [Source("article", si)]
    elif s["task_type"] == "QA":
        parts = re.split(r"(?:^|\n+)passage (\d+):", si["passages"])
        sources = [Source(f"passage{n}", t.strip()) for n, t in zip(parts[1::2], parts[2::2])]
    else:
        raise ValueError(f"task {s['task_type']} is out of scope")
    return {"id": rid, "task": s["task_type"], "model": r["model"], "answer": r["response"], "sources": sources,
            "gold": [{"start": l["start"], "end": l["end"], "text": l["text"], "label_type": l["label_type"]}
                     for l in r["labels"]]}
