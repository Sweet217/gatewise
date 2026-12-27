"""Gateway settings, read from the environment so experiments can change them without code edits."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(f"GATEWISE_{name}", default)


class ConfigError(ValueError):
    """A setting is missing or out of range. Raised at startup, so a typo never runs silently with a default."""


@dataclass(frozen=True)
class Bucket:
    """A token bucket: holds at most `capacity` tokens and refills `refill_per_s` tokens each second."""

    capacity: float
    refill_per_s: float


@dataclass(frozen=True)
class Config:
    ollama_url: str = "http://127.0.0.1:11434"
    redis_url: str = "redis://127.0.0.1:6379/0"
    # A short Redis timeout, with no retries: a hung Redis should cost half a second and a clear 503, not 5 s per call.
    redis_timeout_s: float = 0.5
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
    # The most a request may ask for. A larger value would hold a model's only slot for minutes.
    max_tokens_cap: int = 8192
    # Context window per model. Ollama's default (32k here) makes qwen3:32b's KV cache 8 GB, too big to keep the
    # model fully on a 32 GB Mac's GPU; 4k is plenty for short prompts and keeps it at 1 GB.
    num_ctx: dict[str, int] = field(default_factory=dict)
    default_num_ctx: int = 4096
    # The overflow guard counts this many characters per token. It is meant to overestimate (English is about 4.5),
    # so a prompt that would not fit is skipped before the call. 0 turns the guard off; Ollama's own exact check
    # (truncate false) still refuses a prompt that does not fit.
    guard_chars_per_token: float = 3.0
    # think for requests that do not set it (or reasoning_effort): None keeps each model's own default.
    default_think: bool | None = None
    # In-flight calls per model, counted across every gateway process in Redis. Ollama serves one request per model
    # at a time, so calls past the first wait in its queue; this caps how deep that queue gets.
    max_inflight: dict[str, int] = field(default_factory=dict)
    default_max_inflight: int = 4
    # Groups of models that cannot be loaded at the same time (they do not fit in memory together). Falling back
    # from one to another means waiting for the first one's queue and a cold load.
    exclusive: tuple[tuple[str, ...], ...] = ()
    max_body_bytes: int = 1_048_576
    threads: int = 32
    call_log_path: str = "logs/calls.jsonl"
    # Prefix of the keys one gateway owns: its buckets and breakers. A second gateway can use its own and spend its
    # own quotas.
    key_prefix: str = "gatewise"
    # Prefix of the keys that describe the Ollama instance: in-flight leases, timing averages and warm-up flags.
    # Gateways in front of the same Ollama must share it, because they fill the same per-model queue.
    shared_prefix: str = "gatewise"

    def __post_init__(self):
        if not self.chain:
            raise ConfigError("the chain needs at least one model")
        for name, b in [("client bucket", self.client_bucket), *self.model_buckets.items()]:
            if not (b.capacity > 0 and b.refill_per_s > 0):
                # A refill of 0 would turn an empty bucket into "can never fit" (413), and a fixed quota would
                # still reset when the key's TTL ran out. Neither is supported.
                raise ConfigError(f"{name}: capacity and refill per second must both be above 0")
        positive = {"breaker failures": self.breaker_failures, "breaker window": self.breaker_window_s,
                    "breaker cooldown": self.breaker_cooldown_s, "default timeout": self.default_timeout_s,
                    "default max_tokens": self.default_max_tokens, "max_tokens cap": self.max_tokens_cap,
                    "default num_ctx": self.default_num_ctx, "default max in flight": self.default_max_inflight,
                    "redis timeout": self.redis_timeout_s, "max body bytes": self.max_body_bytes,
                    "threads": self.threads}
        positive.update({f"timeout for {m}": t for m, t in self.timeouts_s.items()})
        positive.update({f"num_ctx for {m}": n for m, n in self.num_ctx.items()})
        positive.update({f"max in flight for {m}": n for m, n in self.max_inflight.items()})
        for name, v in positive.items():
            if not v > 0:
                raise ConfigError(f"{name} must be above 0, got {v}")
        if self.default_max_tokens > self.max_tokens_cap:
            raise ConfigError("the default max_tokens is above the max_tokens cap")
        if self.guard_chars_per_token < 0:
            raise ConfigError("the guard's characters per token cannot be negative (0 turns it off)")
        if not self.key_prefix or not self.shared_prefix:
            raise ConfigError("the Redis key prefixes cannot be empty")

    def bucket_for(self, model: str) -> Bucket:
        return self.model_buckets.get(model, Bucket(capacity=20_000, refill_per_s=400.0))

    def timeout_for(self, model: str) -> float:
        return self.timeouts_s.get(model, self.default_timeout_s)

    def num_ctx_for(self, model: str) -> int:
        return self.num_ctx.get(model, self.default_num_ctx)

    def max_inflight_for(self, model: str) -> int:
        return self.max_inflight.get(model, self.default_max_inflight)

    def group_of(self, model: str) -> tuple[str, ...]:
        """The other models that cannot be loaded together with this one."""
        others: list[str] = []
        for group in self.exclusive:
            if model in group:
                others += [m for m in group if m != model and m not in others]
        return tuple(others)


def _json(name: str, default: str):
    raw = _env(name, default)
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        raise ConfigError(f"GATEWISE_{name} is not valid JSON: {raw!r}") from e


def _number(name: str, default: str, kind=float):
    raw = _env(name, default)
    try:
        return kind(raw)
    except ValueError as e:
        raise ConfigError(f"GATEWISE_{name} must be a number, got {raw!r}") from e


def _think(raw: str) -> bool | None:
    value = raw.strip().lower()
    if value == "":
        return None
    if value in ("true", "false"):
        return value == "true"
    raise ConfigError(f"GATEWISE_DEFAULT_THINK must be true, false or unset, got {raw!r}")


def _pair(name: str, default: str) -> Bucket:
    raw = _env(name, default)
    try:
        cap, refill = (float(x) for x in raw.split(","))
    except ValueError as e:
        raise ConfigError(f"GATEWISE_{name} must be 'capacity,refill_per_second', got {raw!r}") from e
    return Bucket(cap, refill)


def from_env() -> Config:
    """GATEWISE_CHAIN="a,b,c", GATEWISE_MODEL_BUCKETS='{"qwen3:32b": [4000, 50]}' (capacity, refill per second),
    GATEWISE_CLIENT_BUCKET="60,1", GATEWISE_TIMEOUTS='{"qwen3:32b": 90}', GATEWISE_NUM_CTX='{"qwen3:32b": 4096}',
    GATEWISE_MAX_INFLIGHT='{"qwen3:32b": 2}', GATEWISE_EXCLUSIVE='[["qwen3:32b", "qwen3:8b"]]'. The README lists
    every variable."""
    chain = tuple(m.strip() for m in _env("CHAIN", "qwen3:32b,qwen3:8b,qwen2.5:1.5b").split(",") if m.strip())
    try:
        buckets = {m: Bucket(float(c), float(r)) for m, (c, r) in _json("MODEL_BUCKETS", "{}").items()}
        timeouts = {m: float(t) for m, t in _json("TIMEOUTS", "{}").items()}
        num_ctx = {m: int(n) for m, n in _json("NUM_CTX", "{}").items()}
        inflight = {m: int(n) for m, n in _json("MAX_INFLIGHT", "{}").items()}
        groups = _json("EXCLUSIVE", "[]")
        if not isinstance(groups, list) or not all(isinstance(g, list) and len(g) > 1 for g in groups):
            raise ConfigError('GATEWISE_EXCLUSIVE must be a list of model lists, like [["qwen3:32b", "qwen3:8b"]]')
        exclusive = tuple(tuple(str(m) for m in group) for group in groups)
    except (TypeError, ValueError, AttributeError) as e:
        if isinstance(e, ConfigError):
            raise
        raise ConfigError(f"a JSON setting has the wrong shape: {e}") from e
    return Config(
        ollama_url=_env("OLLAMA_URL", "http://127.0.0.1:11434"),
        redis_url=_env("REDIS_URL", "redis://127.0.0.1:6379/0"),
        redis_timeout_s=_number("REDIS_TIMEOUT_S", "0.5"),
        chain=chain,
        model_buckets=buckets,
        client_bucket=_pair("CLIENT_BUCKET", "60,1"),
        timeouts_s=timeouts,
        default_timeout_s=_number("DEFAULT_TIMEOUT_S", "120"),
        breaker_failures=_number("BREAKER_FAILURES", "3", int),
        breaker_window_s=_number("BREAKER_WINDOW_S", "60"),
        breaker_cooldown_s=_number("BREAKER_COOLDOWN_S", "30"),
        default_max_tokens=_number("DEFAULT_MAX_TOKENS", "512", int),
        max_tokens_cap=_number("MAX_TOKENS_CAP", "8192", int),
        num_ctx=num_ctx,
        default_num_ctx=_number("DEFAULT_NUM_CTX", "4096", int),
        guard_chars_per_token=_number("GUARD_CHARS_PER_TOKEN", "3.0"),
        default_think=_think(_env("DEFAULT_THINK", "")),
        max_inflight=inflight,
        default_max_inflight=_number("DEFAULT_MAX_INFLIGHT", "4", int),
        exclusive=exclusive,
        max_body_bytes=_number("MAX_BODY_BYTES", "1048576", int),
        threads=_number("THREADS", "32", int),
        call_log_path=_env("CALL_LOG", "logs/calls.jsonl"),
        key_prefix=_env("KEY_PREFIX", "gatewise"),
        shared_prefix=_env("SHARED_PREFIX", "gatewise"),
    )
