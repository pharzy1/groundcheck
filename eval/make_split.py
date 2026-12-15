"""Freeze the dev/test samples. Run once; the output is committed on its own before any prompt exists.

dev  = 150 responses from RAGTruth's train split   (tuning, debugging)
test = 450 responses from RAGTruth's test split    (scored once)

Scope: QA and Summary tasks only (Data2txt's Yelp records are excluded: own dataset terms, structured
JSON rather than documents). Responses with quality != "good" (truncated, incorrect_refusal) excluded.
Stratified by (task, generating model), proportional with largest remainder, seeded. Dev responses
whose source also appears in the test split are excluded, so no source text is seen in both.
"""
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/ragtruth"
OUT = ROOT / "eval/split.json"
SEED = 20261215
SIZES = {"dev": ("train", 150), "test": ("test", 450)}


def stratified(pool, n, rng):
    strata = defaultdict(list)
    for r in pool:
        strata[(r["task"], r["model"])].append(r)
    keys = sorted(strata)
    total = len(pool)
    quota = {k: n * len(strata[k]) / total for k in keys}
    take = {k: int(quota[k]) for k in keys}
    for k in sorted(keys, key=lambda k: (-(quota[k] - take[k]), k))[: n - sum(take.values())]:
        take[k] += 1
    out = []
    for k in keys:
        items = sorted(strata[k], key=lambda r: int(r["id"]))
        out += rng.sample(items, take[k])
    return sorted(out, key=lambda r: int(r["id"]))


def main():
    src = {s["source_id"]: s for s in map(json.loads, open(DATA / "source_info.jsonl"))}
    resp = [json.loads(l) for l in open(DATA / "response.jsonl")]
    rows = [{"id": r["id"], "source_id": r["source_id"], "split": r["split"], "model": r["model"],
             "task": src[r["source_id"]]["task_type"]}
            for r in resp if src[r["source_id"]]["task_type"] in ("QA", "Summary") and r["quality"] == "good"]
    test_sources = {r["source_id"] for r in rows if r["split"] == "test"}
    rng = random.Random(SEED)
    out = {"seed": SEED, "ragtruth_commit": "c103204b9ce28d6bbad859304bf30de72b8ed8fe",
           "files_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(DATA.glob("*.jsonl"))}}
    for name, (split, n) in SIZES.items():
        pool = [r for r in rows if r["split"] == split and (split == "test" or r["source_id"] not in test_sources)]
        picked = stratified(pool, n, rng)
        out[name] = [r["id"] for r in picked]
        out[f"{name}_pool_size"] = len(pool)
        out[f"{name}_by_task"] = {t: sum(r["task"] == t for r in picked) for t in ("QA", "Summary")}
    assert not set(out["dev"]) & set(out["test"])
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print({k: v for k, v in out.items() if k not in ("dev", "test")})


if __name__ == "__main__":
    main()
