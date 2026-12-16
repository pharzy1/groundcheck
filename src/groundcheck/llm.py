"""Anthropic API wrapper: JSON-schema outputs, a disk cache of every call, a token/cost meter,
a per-run --max-cost limit and a project-wide hard cap.

Prices: https://platform.claude.com/docs/en/about-claude/pricing, checked 2026-12-15.
Claude Haiku 5.5: prompts up to 100,000 tokens $0.10 input / $0.50 output per MTok
($0.125 5-minute cache write, $0.01 cache read); prompts over 100,000 tokens $0.50 / $2.50
($0.625, $0.05). The prompt length counts all input tokens, cached ones included. No prompt caching
is requested here, so only input and output prices apply in practice.

Cost guard: before an uncached call, its worst case (exact input tokens from count_tokens, plus
max_tokens of output, at the higher price tier if the prompt is long) is added to what this run and
the whole project have spent. If that would cross the run limit or the project cap, the call is not
made and CostLimitExceeded is raised. Spent money is read from a usage log of every call ever made
(USAGE_LOG), so the cap holds across runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(os.environ.get("GROUNDCHECK_HOME", Path.cwd()))
CACHE_DIR = ROOT / ".cache/llm"       # default; LLM(cache_dir=...) or GROUNDCHECK_CACHE_DIR override it
USAGE_LOG = ROOT / "usage/usage.jsonl"   # tokens and cost only, never prompt or response text
PROJECT_CAP_USD = 15.00

DEFAULT_MODEL = "claude-haiku-5-5"
PRICES_CHECKED = "2026-12-15"
# model -> (long-prompt threshold in tokens, (input, output) $/MTok up to it, (input, output) above it)
PRICES = {
    "claude-haiku-5-5": (100_000, (0.10, 0.50), (0.50, 2.50)),
}
# Additional rates per MTok for cache reads/writes, as multiples of input (pricing page): reads 0.1x,
# 5-minute writes 1.25x.
CACHE_READ_X, CACHE_WRITE_X = 0.1, 1.25


class CostLimitExceeded(RuntimeError):
    pass


class CacheMiss(CostLimitExceeded):
    """max_cost is 0 (cache-only, e.g. CI on committed results) and a call is not in the cache."""


def price(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float:
    if model not in PRICES:
        raise ValueError(f"no price recorded for {model}; add it to PRICES with the date checked")
    threshold, low, high = PRICES[model]
    pin, pout = high if input_tokens + cache_read + cache_write > threshold else low
    return (input_tokens * pin + output_tokens * pout
            + cache_read * pin * CACHE_READ_X + cache_write * pin * CACHE_WRITE_X) / 1e6


def project_spent() -> float:
    if not USAGE_LOG.exists():
        return 0.0
    return sum(json.loads(l)["cost_usd"] for l in USAGE_LOG.read_text().splitlines() if l.strip())


@dataclass
class Meter:
    """Usage of one run."""
    max_cost: float = 1.00
    run_label: str = ""
    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_if_uncached_usd: float = 0.0   # what every call of this run would cost without the cache
    reserved_usd: float = 0.0           # worst case of calls in flight (parallel runs)
    latencies: list[float] = field(default_factory=list)

    def summary(self) -> dict:
        return {"calls": self.calls, "cached_calls": self.cached_calls, "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens, "cost_usd": round(self.cost_usd, 6),
                "cost_if_uncached_usd": round(self.cost_if_uncached_usd, 6),
                "project_total_usd": round(project_spent(), 6), "project_cap_usd": PROJECT_CAP_USD}


class LLM:
    def __init__(self, model: str = DEFAULT_MODEL, meter: Meter | None = None, client=None, cache: bool = True,
                 cache_dir: str | Path | None = None):
        """cache_dir: where calls are cached (default GROUNDCHECK_CACHE_DIR, else ./.cache/llm). Entries
        are plain JSON files keyed by a hash of the full request, so a committed cache directory replays
        the same results at $0. With meter.max_cost == 0 the LLM is cache-only: a miss raises CacheMiss
        before any API call (no key needed)."""
        self.model = model
        self.meter = meter or Meter()
        self._client = client
        self.cache = cache
        self.cache_dir = Path(cache_dir or os.environ.get("GROUNDCHECK_CACHE_DIR") or CACHE_DIR)
        self.used_cache_files: set[Path] = set()
        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Lock] = {}   # one lock per cache key: identical concurrent requests
                                                          # make one API call and share its answer

    def _cache_only_check(self, what: str):
        if self.meter.max_cost <= 0:
            raise CacheMiss(f"{what} is not in the cache at {self.cache_dir} and max cost is $0 (cache-only)")

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(max_retries=6)
        return self._client

    def count_tokens(self, text: str) -> int:
        """Input tokens of `text` as one user message (free endpoint; cached on disk)."""
        key = hashlib.sha256(json.dumps({"count_tokens": self.model, "text": text}).encode()).hexdigest()
        path = self.cache_dir / "count" / f"{key}.json"
        if self.cache and path.exists():
            self.used_cache_files.add(path)
            return json.loads(path.read_text())["input_tokens"]
        self._cache_only_check("a token count")
        n = self.client.messages.count_tokens(model=self.model, messages=[{"role": "user", "content": text}]).input_tokens
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"input_tokens": n}))
        self.used_cache_files.add(path)
        return n

    def json(self, *, purpose: str, version: str, system: str, user: str, schema: dict, max_tokens: int,
             effort: str = "low", thinking: str = "disabled") -> dict:
        """One call with a JSON-schema output. Returns {"data", "usage", "cached", "latency_s"}.
        `version` (the prompt version) is part of the cache key."""
        params = {
            "model": self.model, "max_tokens": max_tokens, "system": system,
            "messages": [{"role": "user", "content": user}],
            "thinking": {"type": thinking},
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        }
        key = hashlib.sha256(json.dumps({"prompt_version": version, **params}, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / key[:2] / f"{key}.json"
        with self._lock:
            key_lock = self._inflight.setdefault(key, threading.Lock())
        with key_lock:   # before 2026-12-16 two threads could both miss, both call the API, and the cache kept
                         # only the last answer (see TEST_PLAN.md post-run notes)
            return self._json_locked(purpose, version, params, path, max_tokens)

    def _json_locked(self, purpose, version, params, path, max_tokens):
        system = params["system"]
        if self.cache and path.exists():
            self.used_cache_files.add(path)
            rec = json.loads(path.read_text())
            with self._lock:
                self.meter.cached_calls += 1
                self.meter.cost_if_uncached_usd += price(self.model, rec["usage"]["input_tokens"], rec["usage"]["output_tokens"])
                self._log(purpose, version, rec["usage"], cost=0.0, cached=True)
            return {"data": rec["data"], "usage": rec["usage"], "cached": True, "latency_s": rec["latency_s"]}

        self._cache_only_check(f"a {purpose} call")
        n_in = self.client.messages.count_tokens(
            model=self.model, system=system, messages=params["messages"],
            thinking=params["thinking"], output_config=params["output_config"]).input_tokens
        worst = price(self.model, n_in, max_tokens)
        with self._lock:
            spent = project_spent()
            if self.meter.cost_usd + self.meter.reserved_usd + worst > self.meter.max_cost:
                raise CostLimitExceeded(f"run limit ${self.meter.max_cost:.2f}: spent ${self.meter.cost_usd:.4f}, "
                                        f"next call could cost ${worst:.4f}")
            if spent + self.meter.reserved_usd + worst > PROJECT_CAP_USD:
                raise CostLimitExceeded(f"project cap ${PROJECT_CAP_USD:.2f}: spent ${spent:.4f}, next call could cost ${worst:.4f}")
            self.meter.reserved_usd += worst
        try:
            t0 = time.monotonic()
            resp = self.client.messages.create(**params)
            latency = time.monotonic() - t0
        finally:
            with self._lock:
                self.meter.reserved_usd -= worst
        u = resp.usage
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "cache_read_input_tokens": u.cache_read_input_tokens or 0,
                 "cache_creation_input_tokens": u.cache_creation_input_tokens or 0}
        cost = price(self.model, usage["input_tokens"], usage["output_tokens"],
                     usage["cache_read_input_tokens"], usage["cache_creation_input_tokens"])
        with self._lock:
            self.meter.calls += 1
            self.meter.input_tokens += usage["input_tokens"]
            self.meter.output_tokens += usage["output_tokens"]
            self.meter.cost_usd += cost
            self.meter.cost_if_uncached_usd += cost
            self.meter.latencies.append(latency)
            self._log(purpose, version, usage, cost=cost, cached=False, latency=latency)
        if resp.stop_reason != "end_turn":
            raise RuntimeError(f"{purpose}: stop_reason={resp.stop_reason}")
        text = next(b.text for b in resp.content if b.type == "text")
        data = json.loads(text)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"data": data, "usage": usage, "latency_s": latency, "model": self.model,
                                    "prompt_version": version}))
        self.used_cache_files.add(path)
        return {"data": data, "usage": usage, "cached": False, "latency_s": latency}

    def _log(self, purpose, version, usage, cost, cached, latency=None):
        USAGE_LOG.parent.mkdir(parents=True, exist_ok=True)
        with USAGE_LOG.open("a") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": self.meter.run_label,
                                "purpose": purpose, "prompt_version": version, "model": self.model, "cached": cached, **usage,
                                "cost_usd": round(cost, 8), "latency_s": None if latency is None else round(latency, 3)}) + "\n")
