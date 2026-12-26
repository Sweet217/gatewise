"""The fallback chain: try each model in order and move down when one is rate limited, broken, failing or too slow.

Every attempt is recorded (model, outcome, reason, latency), because which model really answered is part of what an
experiment measures, not a hidden detail.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .bucket import Breaker, Buckets
from .config import Config
from .metrics import Metrics
from .upstream import Completion, Ollama, UpstreamError, UpstreamTimeout


@dataclass
class Attempt:
    model: str
    outcome: str  # ok | rate_limited | circuit_open | timeout | error | deadline
    detail: str = ""
    latency_ms: int = 0
    retry_after_ms: int = 0

    def as_dict(self) -> dict:
        d = {"model": self.model, "outcome": self.outcome, "latency_ms": self.latency_ms}
        if self.detail:
            d["detail"] = self.detail
        if self.retry_after_ms:
            d["retry_after_ms"] = self.retry_after_ms
        return d


@dataclass
class Routed:
    model: str
    completion: Completion
    attempts: list[Attempt] = field(default_factory=list)


class NoModelAnswered(Exception):
    def __init__(self, attempts: list[Attempt]):
        super().__init__("no model in the chain answered")
        self.attempts = attempts

    @property
    def only_capacity(self) -> bool:
        """Every attempt was refused for capacity (bucket or breaker): the client should retry later (429)."""
        return all(a.outcome in ("rate_limited", "circuit_open") for a in self.attempts)

    @property
    def too_large(self) -> bool:
        """Every model refused because the call is bigger than its whole bucket: retrying can never succeed."""
        return all(a.outcome == "rate_limited" and a.retry_after_ms == -1 for a in self.attempts)

    @property
    def retry_after_s(self) -> int:
        waits = [a.retry_after_ms for a in self.attempts if a.retry_after_ms > 0]
        return max(1, -(-min(waits) // 1000)) if waits else 30

    @property
    def deadline_hit(self) -> bool:
        return any(a.outcome in ("deadline", "timeout") for a in self.attempts)


def estimate_tokens(messages: list[dict], max_tokens: int) -> int:
    """About 4 characters per token for the prompt, plus the most the model may write. Charged before the call and
    corrected after it with the real counts."""
    chars = sum(len(str(m.get("content", ""))) for m in messages)
    return chars // 4 + max_tokens


class Router:
    def __init__(self, cfg: Config, buckets: Buckets, breaker: Breaker, upstream: Ollama, metrics: Metrics):
        self.cfg, self.buckets, self.breaker, self.upstream, self.m = cfg, buckets, breaker, upstream, metrics

    def chain_for(self, requested: str | None) -> list[str]:
        if not requested or requested == "auto":
            return list(self.cfg.chain)
        if requested in self.cfg.chain:
            return list(self.cfg.chain[self.cfg.chain.index(requested):])
        return [requested]  # a model outside the chain: no fallback, the caller asked for exactly this one

    def route(self, requested: str | None, messages: list[dict], *, max_tokens: int, temperature: float | None = None,
              seed: int | None = None, think: bool | None = None, deadline_s: float | None = None) -> Routed:
        chain = self.chain_for(requested)
        cost = estimate_tokens(messages, max_tokens)
        end = time.monotonic() + deadline_s if deadline_s else None
        attempts: list[Attempt] = []
        for i, model in enumerate(chain):
            if attempts:
                prev = attempts[-1]
                self.m.fallbacks.labels(prev.model, model, prev.outcome).inc()
            attempt = self._try(model, messages, cost, max_tokens, temperature, seed, think, end)
            attempts.append(attempt[0])
            self.m.attempts.labels(model, attempt[0].outcome).inc()
            if attempt[1] is not None:
                return Routed(model, attempt[1], attempts)
            if attempt[0].outcome == "deadline":
                break
        raise NoModelAnswered(attempts)

    def _try(self, model, messages, cost, max_tokens, temperature, seed, think, end):
        if self.breaker.is_open(model):
            return Attempt(model, "circuit_open"), None
        bucket = self.cfg.bucket_for(model)
        take = self.buckets.take(f"model:{model}", bucket, cost)
        self.m.bucket_tokens.labels(model).set(take.tokens_left)
        if not take.allowed:
            # retry_after_ms is -1 when the call is bigger than this model's whole bucket: waiting never helps.
            return Attempt(model, "rate_limited", retry_after_ms=take.retry_after_ms), None
        timeout = self.cfg.timeout_for(model)
        if end is not None:
            left = end - time.monotonic()
            if left <= 0.05:
                self.buckets.refund(f"model:{model}", bucket, cost)
                return Attempt(model, "deadline", "the request's deadline passed before this model"), None
            timeout = min(timeout, left)
        start = time.perf_counter()
        try:
            c = self.upstream.chat(model, messages, max_tokens=max_tokens, temperature=temperature, seed=seed,
                                   think=think, timeout_s=timeout, num_ctx=self.cfg.num_ctx_for(model))
        except UpstreamTimeout as e:
            ms = int((time.perf_counter() - start) * 1000)
            if self.breaker.failure(model):
                self.m.breaker_open.labels(model).inc()
            outcome = "deadline" if end is not None and end - time.monotonic() <= 0.05 else "timeout"
            return Attempt(model, outcome, str(e), ms), None
        except UpstreamError as e:
            ms = int((time.perf_counter() - start) * 1000)
            self.buckets.refund(f"model:{model}", bucket, cost)  # the model did no work for this call
            if self.breaker.failure(model):
                self.m.breaker_open.labels(model).inc()
            return Attempt(model, "error", str(e), ms), None
        self.breaker.success(model)
        used = c.prompt_tokens + c.completion_tokens
        if used and used < cost:
            self.buckets.refund(f"model:{model}", bucket, cost - used)
        self.m.upstream_latency.labels(model).observe(c.latency_s)
        self.m.tokens.labels(model, "prompt").inc(c.prompt_tokens)
        self.m.tokens.labels(model, "completion").inc(c.completion_tokens)
        return Attempt(model, "ok", latency_ms=int(c.latency_s * 1000)), c
