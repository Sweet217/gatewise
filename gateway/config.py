"""Gateway settings, read from the environment so experiments can change them without code edits."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(f"GATEWISE_{name}", default)


@dataclass(frozen=True)
class Bucket:
    """A token bucket: holds at most `capacity` tokens and refills `refill_per_s` tokens each second."""

    capacity: float
    refill_per_s: float


@dataclass(frozen=True)
class Config:
    ollama_url: str = "http://127.0.0.1:11434"
    redis_url: str = "redis://127.0.0.1:6379/0"
    # The fallback chain, strongest first. A request for "auto" starts at the top; a request for a model in the
    # chain starts at that model and can only fall back to the ones below it.
    chain: tuple[str, ...] = ("qwen3:32b", "qwen3:8b", "qwen2.5:1.5b")
    # Per model: a budget of estimated tokens (prompt + max completion). An empty bucket sends the call down the chain.
    model_buckets: dict[str, Bucket] = field(default_factory=dict)
    # Per client (the X-Client-Id header): requests. An empty bucket answers 429; it never falls back.
    client_bucket: Bucket = Bucket(capacity=60, refill_per_s=1.0)
    # Per attempt timeout in seconds, per model. The request's own deadline (X-Deadline-Ms) can make it shorter.
    timeouts_s: dict[str, float] = field(default_factory=dict)
    default_timeout_s: float = 120.0
    # Circuit breaker: after `breaker_failures` errors or timeouts within `breaker_window_s`, skip the model for
    # `breaker_cooldown_s` seconds.
    breaker_failures: int = 3
    breaker_window_s: float = 60.0
    breaker_cooldown_s: float = 30.0
    default_max_tokens: int = 512
    # Context window per model. Ollama's default (32k here) makes qwen3:32b's KV cache 8 GB, too big to keep the
    # model fully on a 32 GB Mac's GPU; 4k is plenty for short prompts and keeps it at 1 GB.
    num_ctx: dict[str, int] = field(default_factory=dict)
    default_num_ctx: int = 4096
    call_log_path: str = "logs/calls.jsonl"
    key_prefix: str = "gatewise"

    def bucket_for(self, model: str) -> Bucket:
        return self.model_buckets.get(model, Bucket(capacity=20_000, refill_per_s=400.0))

    def timeout_for(self, model: str) -> float:
        return self.timeouts_s.get(model, self.default_timeout_s)

    def num_ctx_for(self, model: str) -> int:
        return self.num_ctx.get(model, self.default_num_ctx)


def from_env() -> Config:
    """GATEWISE_CHAIN="a,b,c", GATEWISE_MODEL_BUCKETS='{"qwen3:32b": [4000, 50]}' (capacity, refill per second),
    GATEWISE_CLIENT_BUCKET="60,1", GATEWISE_TIMEOUTS='{"qwen3:32b": 90}', GATEWISE_NUM_CTX='{"qwen3:32b": 4096}'."""
    chain = tuple(m.strip() for m in _env("CHAIN", "qwen3:32b,qwen3:8b,qwen2.5:1.5b").split(",") if m.strip())
    buckets = {m: Bucket(float(c), float(r)) for m, (c, r) in json.loads(_env("MODEL_BUCKETS", "{}")).items()}
    cap, refill = (float(x) for x in _env("CLIENT_BUCKET", "60,1").split(","))
    return Config(
        ollama_url=_env("OLLAMA_URL", "http://127.0.0.1:11434"),
        redis_url=_env("REDIS_URL", "redis://127.0.0.1:6379/0"),
        chain=chain,
        model_buckets=buckets,
        client_bucket=Bucket(cap, refill),
        timeouts_s={m: float(t) for m, t in json.loads(_env("TIMEOUTS", "{}")).items()},
        default_timeout_s=float(_env("DEFAULT_TIMEOUT_S", "120")),
        default_max_tokens=int(_env("DEFAULT_MAX_TOKENS", "512")),
        num_ctx={m: int(n) for m, n in json.loads(_env("NUM_CTX", "{}")).items()},
        default_num_ctx=int(_env("DEFAULT_NUM_CTX", "4096")),
        call_log_path=_env("CALL_LOG", "logs/calls.jsonl"),
    )
