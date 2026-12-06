"""Model calls with a record/replay cache.

Every answer is stored on disk under a key made from the model, the messages, the temperature
and the sample index. Run once in `live` mode with an API key, commit the cache, and CI runs
in `replay` mode: same answers, no key, no cost, no flakiness. A miss in replay mode raises
ReplayMiss, which the pytest plugin turns into a skip.

Live calls are paced (`rpm`) and retried with exponential backoff when the provider says
"too many requests", which free tiers do often. If the limit outlasts every retry, the
client raises RateLimited; everything answered so far is already cached, so running the same
command again picks up where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

Mode = Literal["live", "replay"]
Messages = list[dict[str, str]]


class ReplayMiss(Exception):
    """Replay mode asked for an answer that was never recorded."""


class RateLimited(Exception):
    """The provider kept refusing with 'too many requests' after every retry."""


_RETRYABLE = {"RateLimitError", "ServiceUnavailableError"}


def is_rate_limit(exc: BaseException) -> bool:
    """Worth waiting for: 429 too many requests, 503 overloaded ("high demand").
    Matches LiteLLM's exception names or the HTTP status, without importing LiteLLM."""
    return type(exc).__name__ in _RETRYABLE or getattr(exc, "status_code", None) in (429, 503)


@dataclass
class Stats:
    live_calls: int = 0
    cache_hits: int = 0
    replay_misses: int = 0
    cost_usd: float = 0.0


class Cache:
    """One JSON file per answer, sharded by key prefix, so diffs stay readable in git."""

    def __init__(self, root: Path | str):
        self.root = Path(root)

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        path = self._path(key)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, value: dict) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@dataclass
class LLMClient:
    model: str
    cache: Cache | None = None
    mode: Mode = "live"
    timeout: float = 120.0    # big free models can take 30s+ under load
    retries: int = 6          # on 429/503: wait backoff, 2x, 4x... (capped) then give up
    backoff: float = 10.0     # seconds before the first retry
    max_backoff: float = 60.0
    rpm: float = 0.0          # max live calls per minute; 0 means no pacing
    stats: Stats = field(default_factory=Stats)
    sleep: Callable[[float], None] = field(default=time.sleep, repr=False, compare=False)
    _last_call: float = field(default=0.0, repr=False, compare=False)

    def with_model(self, model: str) -> LLMClient:
        """Same cache, mode and stats, different model (e.g. a cheap app model, a strong judge)."""
        return replace(self, model=model)

    def cache_key(self, messages: Messages, temperature: float = 0.0, sample: int = 0) -> str:
        payload = json.dumps(
            {"model": self.model, "messages": messages, "temperature": temperature, "sample": sample},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def complete(self, messages: Messages, temperature: float = 0.0, sample: int = 0) -> str:
        key = self.cache_key(messages, temperature, sample)
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                self.stats.cache_hits += 1
                return hit["text"]
        if self.mode == "replay":
            self.stats.replay_misses += 1
            raise ReplayMiss(
                f"no recorded answer from {self.model} for this prompt; "
                "run once with --llm-mode live (and an API key) to record it"
            )
        text, cost = self._call_with_retries(messages, temperature)
        self.stats.live_calls += 1
        self.stats.cost_usd += cost
        if self.cache is not None and text.strip():  # never record an empty answer
            self.cache.put(key, {"model": self.model, "messages": messages, "text": text})
        return text

    def _call_with_retries(self, messages: Messages, temperature: float) -> tuple[str, float]:
        for attempt in range(self.retries + 1):
            if self.rpm > 0:
                wait = self._last_call + 60.0 / self.rpm - time.monotonic()
                if wait > 0:
                    self.sleep(wait)
                self._last_call = time.monotonic()
            try:
                return self._call(messages, temperature)
            except Exception as exc:
                if not is_rate_limit(exc):
                    raise
                if attempt == self.retries:
                    raise RateLimited(
                        f"{self.model} is still refusing (rate limit or overload) after {self.retries} retries. "
                        "Answers so far are cached: run the same command again later to continue, "
                        "lower the pace with --rpm / LLM_REGRESS_RPM, or use another model."
                    ) from exc
                delay = min(self.backoff * 2**attempt, self.max_backoff)
                print(f"    {self.model} busy ({type(exc).__name__}); waiting {delay:.0f}s "
                      f"(retry {attempt + 1}/{self.retries})", file=sys.stderr, flush=True)
                self.sleep(delay)
        raise AssertionError("unreachable")

    def _call(self, messages: Messages, temperature: float) -> tuple[str, float]:
        import litellm  # slow import, only paid when a live call is needed

        litellm.suppress_debug_info = True  # no banner on every 429; we report retries ourselves
        litellm.drop_params = True  # some models reject temperature; drop it rather than fail
        response = litellm.completion(
            model=self.model, messages=messages, temperature=temperature, timeout=self.timeout
        )
        text = response.choices[0].message.content or ""
        try:
            cost = float(litellm.completion_cost(completion_response=response) or 0.0)
        except Exception:  # noqa: BLE001 - unknown pricing for this model: report 0 rather than crash
            cost = 0.0
        return text, cost
