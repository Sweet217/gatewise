"""The fallback chain: try each model in order and move down when one cannot take the call or fails.

Before a model is called, the router checks, in this order, without charging anything:
  too_long      the prompt plus max_tokens cannot fit the model's context window
  deadline      the request's deadline has already passed
  circuit_open  the model failed repeatedly and is resting
  too_slow      even idle and loaded, a call like this one takes longer than the time left
  cold          the model is not loaded and the load would not fit in the time left (a warm-up starts)
  busy          the model is at its in-flight cap, or the calls ahead of this one would not leave it time
  rate_limited  the model's token bucket cannot cover the estimate
Then the model is called. Its answer can still be: ok, timeout, deadline, error, too_long, not_found, busy,
unsupported or bad_request (see upstream.UpstreamError).

Every attempt is recorded (model, outcome, reason, latency, and what was charged), because which model really
answered is part of what an experiment measures, not a hidden detail.

Redis writes after a model answered are best effort: a Redis blip must not throw away an answer a model spent
minutes on (the client would retry, and the work would be done twice). A missed write heals itself: a lease left
behind expires, and a bucket refills. A Redis error before any answer ends the request (503), but the attempts made
until then stay on record (RedisUnavailable), because a model may already have run for this request.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

import redis

from .bucket import Breaker, Buckets
from .catalog import Catalog
from .config import Config
from .inflight import Ewma, Leases, Timing
from .metrics import Metrics
from .status import Verdict, classify
from .upstream import Completion, GenParams, Ollama, UpstreamError, UpstreamTimeout

# The overflow guard's allowance for the chat template, measured on qwen2.5:1.5b: the default system prompt and
# the turn markers add about 32 tokens per request and 6 per message.
GUARD_TOKENS_PER_REQUEST = 32
GUARD_TOKENS_PER_MESSAGE = 6
LEASE_EXTRA_S = 30.0  # a lease outlives its attempt's timeout by this much, then expires on its own
COLD_LOAD_S = 1.0  # a load_duration above this is a cold load when the model was not listed as loaded
RELOAD_S = 5.0  # a model listed as loaded that reports more than this was unloaded after admission


@dataclass
class Attempt:
    model: str
    outcome: str  # see the module docstring
    detail: str = ""
    latency_ms: int = 0
    retry_after_ms: int = 0  # for refusals that can clear: how long until they might; -1 for "never" (bucket)
    charged: int = 0  # tokens this attempt left charged to the model's bucket
    inflight: int | None = None  # other calls in flight on this model when this one started
    resident: bool | None = None  # whether the model was loaded when this attempt started (None: unknown)
    load_s: float | None = None
    queue_s: float | None = None
    think_dropped: bool = False  # the client asked for thinking (think true) and this model could not give it
    think_sent: bool | None = None  # the think value really sent to Ollama (None: not sent)
    context_shifted: bool = False
    prompt_tokens: int | None = None  # too_long: the prompt's size (exact from Ollama, or the guard's estimate)
    num_ctx: int | None = None
    exact: bool = False

    def as_dict(self) -> dict:
        d: dict = {"model": self.model, "outcome": self.outcome, "latency_ms": self.latency_ms}
        for key in ("detail", "retry_after_ms", "charged", "think_dropped", "context_shifted"):
            if getattr(self, key):
                d[key] = getattr(self, key)
        for key in ("inflight", "resident", "load_s", "queue_s", "prompt_tokens", "num_ctx"):
            if getattr(self, key) is not None:
                d[key] = getattr(self, key)
        if self.outcome == "too_long":
            d["exact"] = self.exact
        return d


@dataclass
class Routed:
    model: str
    completion: Completion
    attempts: list[Attempt] = field(default_factory=list)
    redis_errors: list[str] = field(default_factory=list)


class NoModelAnswered(Exception):
    def __init__(self, attempts: list[Attempt], *, outside_chain: bool, max_tokens: int,
                 redis_errors: list[str] | None = None):
        super().__init__("no model in the chain answered")
        self.attempts = attempts
        self.outside_chain = outside_chain
        self.max_tokens = max_tokens
        self.redis_errors = redis_errors or []

    def verdict(self) -> Verdict:
        return classify(self.attempts, outside_chain=self.outside_chain, max_tokens=self.max_tokens)


class RedisUnavailable(redis.RedisError):
    """Redis failed before any model answered. It carries the attempts made so far and the best-effort writes that
    failed, so the call log and the 503 still show a model that ran before Redis went away. It is a RedisError, so
    code that catches those still catches it."""

    def __init__(self, attempts: list[Attempt], redis_errors: list[str]):
        super().__init__("Redis failed before a model answered")
        self.attempts = attempts
        self.redis_errors = redis_errors


class ClientGone(Exception):
    """The client closed the connection, so no further model is tried for it."""

    def __init__(self, attempts: list[Attempt]):
        super().__init__("the client went away")
        self.attempts = attempts


def _chars(messages: list[dict]) -> int:
    return sum(len(m["content"]) for m in messages)


def estimate_tokens(messages: list[dict], max_tokens: int) -> int:
    """About 4 characters per token for the prompt, plus the most the model may write. Charged to the bucket
    before the call and corrected after it with the real counts."""
    return _chars(messages) // 4 + max_tokens


def own_run(t: Timing, max_tokens: int) -> float:
    """How long this call should run once it starts: the model's average call, or max_tokens at the model's measured
    seconds per token when that is less. So a 5-token request is not judged by the 100 s that one 2,000-token call
    took. 0 when nothing is measured yet."""
    if not t.run:
        return 0.0
    if t.per_token:
        return min(t.run, t.per_token * max_tokens)
    return t.run


def guard_tokens(messages: list[dict], chars_per_token: float) -> int:
    """A deliberately high estimate of the prompt's tokens, for the overflow guard. Dense text (numbers, code,
    Chinese) can still beat it; Ollama's exact check (truncate false) catches those."""
    return math.ceil(_chars(messages) / chars_per_token) + GUARD_TOKENS_PER_REQUEST + \
        GUARD_TOKENS_PER_MESSAGE * len(messages)


@dataclass
class _Call:
    call_id: str
    end: float | None
    redis_errors: list[str] = field(default_factory=list)
    below: tuple[str, ...] = ()  # the models after the current one in this request's chain


def _spawn(fn: Callable[[], None]) -> None:
    threading.Thread(target=fn, daemon=True).start()


class Router:
    def __init__(self, cfg: Config, buckets: Buckets, breaker: Breaker, upstream: Ollama, metrics: Metrics, *,
                 leases: Leases, ewma: Ewma, catalog: Catalog, spawn: Callable[[Callable[[], None]], None] = _spawn):
        self.cfg, self.buckets, self.breaker, self.upstream, self.m = cfg, buckets, breaker, upstream, metrics
        self.leases, self.ewma, self.catalog, self.spawn = leases, ewma, catalog, spawn

    def chain_for(self, requested: str | None) -> list[str]:
        if not requested or requested == "auto":
            return list(self.cfg.chain)
        if requested in self.cfg.chain:
            return list(self.cfg.chain[self.cfg.chain.index(requested):])
        return [requested]  # a model outside the chain: no fallback, the caller asked for exactly this one

    def label(self, model: str) -> str:
        """The metric label for a model: models outside the chain share one label, so labels stay bounded."""
        return model if model in self.cfg.chain else "other"

    def _safe(self, call: _Call, op: str, fn, *args):
        """Run a Redis write whose failure must not cost the client its answer. Counted, noted, and skipped."""
        try:
            return fn(*args)
        except redis.RedisError:
            self.m.redis_errors.labels(op).inc()
            call.redis_errors.append(op)
            return None

    def route(self, requested: str | None, messages: list[dict], params: GenParams, *, call_id: str = "",
              deadline_s: float | None = None, client_gone: Callable[[], bool] | None = None) -> Routed:
        chain = self.chain_for(requested)
        cost = estimate_tokens(messages, params.max_tokens)
        cpt = self.cfg.guard_chars_per_token
        guess = guard_tokens(messages, cpt) if cpt > 0 else None
        call = _Call(call_id or uuid.uuid4().hex, time.monotonic() + deadline_s if deadline_s else None)
        attempts: list[Attempt] = []
        exact: int | None = None  # the prompt's real token count, once a model's runner has counted it
        for i, model in enumerate(chain):
            if client_gone is not None and client_gone():
                raise ClientGone(attempts)
            if attempts:
                prev = attempts[-1]
                self.m.fallbacks.labels(self.label(prev.model), self.label(model), prev.outcome).inc()
            call.below = tuple(chain[i + 1:])
            try:
                a, c = self._try(call, model, messages, params, cost, guess, exact)
            except redis.RedisError as e:
                raise RedisUnavailable(attempts, call.redis_errors) from e
            attempts.append(a)
            self.m.attempts.labels(self.label(model), a.outcome).inc()
            if c is not None:
                return Routed(model, c, attempts, call.redis_errors)
            if a.outcome in ("deadline", "bad_request"):
                break
            if a.outcome == "too_long" and a.exact and a.prompt_tokens:
                exact = a.prompt_tokens
        raise NoModelAnswered(attempts, outside_chain=requested not in (None, "auto") and
                              requested not in self.cfg.chain, max_tokens=params.max_tokens,
                              redis_errors=call.redis_errors)

    # Checks before the call ----------------------------------------------------------------------------------------

    def _too_long(self, model: str, max_tokens: int, guess: int | None, exact: int | None) -> Attempt | None:
        num_ctx = self.cfg.num_ctx_for(model)
        if exact is not None:
            # A count from another model's runner. The chain's models share Qwen tokenizers, but their chat
            # templates differ a little, so allow a small margin before skipping.
            if exact - max(32, exact // 50) + max_tokens > num_ctx:
                return Attempt(model, "too_long", f"{exact} prompt tokens (counted by Ollama) + max_tokens "
                               f"{max_tokens} > num_ctx {num_ctx}", prompt_tokens=exact, num_ctx=num_ctx, exact=True)
        elif guess is not None and guess + max_tokens > num_ctx:
            return Attempt(model, "too_long", f"about {guess} prompt tokens (estimated) + max_tokens {max_tokens} "
                           f"> num_ctx {num_ctx}", prompt_tokens=guess, num_ctx=num_ctx)
        return None

    def _admit(self, call: _Call, model: str, budget: float, timeout: float, max_tokens: int,
               lease_ms: int) -> tuple[Attempt | None, int, bool | None]:
        """Take an in-flight lease if the model can finish this call in time. Returns (refusal or None,
        calls in flight before this one, whether the model is loaded)."""
        t = self.ewma.get(model)
        resident = self.catalog.resident(model)
        own = own_run(t, max_tokens)
        if own > budget:
            # Even idle and loaded, the model would not finish. Waiting cannot help, so this is not "busy", and the
            # request's final answer must not promise that a retry will work.
            return Attempt(model, "too_slow", f"a call like this takes about {own:.1f} s, more than the "
                           f"{budget:.1f} s left", resident=resident), 0, resident
        if resident is False:
            refusal = self._cold(call, model, t, own, budget, timeout)
            if refusal:
                return refusal, 0, resident
        # Expected wait before this call starts: the queues of models that must unload first, then a cold load.
        wait, blockers = 0.0, []
        for other in self.cfg.group_of(model):
            n = self.leases.count(other)
            other_run = self.ewma.get(other).run
            if n and other_run:
                wait += n * other_run
                blockers.append(other)
        if resident is False and t.cold:
            wait += t.cold
        cap = self.cfg.max_inflight_for(model)
        # Each call ahead of this one takes about the average run time, then this one runs for its own time. Admit
        # while (in flight x run time) + this call's own time fits in what the wait leaves of the budget. This
        # call's own time is scaled to its max_tokens (own_run), so one long call cannot keep short requests off an
        # idle model, which would also stop the average from ever being fed again. With no run time measured yet,
        # only the cap applies.
        room = budget - wait - own
        if room < 0:
            limit = 0
        elif t.run:
            limit = min(cap, math.floor(room / t.run) + 1)
        else:
            limit = cap
        retry_ms = math.ceil(t.run * 1000) if t.run else 1000
        if limit < 1:
            # too_slow and cold above cover this call's own run and load, so only the group's queues get here.
            why = f"would wait about {wait:.1f} s for {', '.join(blockers)} to unload" if blockers else \
                f"would wait about {wait:.1f} s, more than the {budget - own:.1f} s left"
            return Attempt(model, "busy", why, retry_after_ms=retry_ms, resident=resident), 0, resident
        try:
            lease = self.leases.acquire(model, call.call_id, limit, lease_ms)
        except redis.RedisError:
            # The script may have run in Redis and only its reply been lost. Take the lease back now (removing one
            # that was never added does nothing), or it would hold a slot for the attempt's timeout plus 30 s.
            self._safe(call, "lease_release", self.leases.release, model, call.call_id)
            raise
        if not lease.acquired:
            n = lease.inflight_before
            calls = "1 call" if n == 1 else f"{n} calls"
            why = f"{calls} in flight, the cap is {cap}" if n >= cap else \
                f"{calls} in flight at about {t.run:.1f} s each, then this one (about {own:.1f} s), would not " \
                f"finish within {budget - wait:.1f} s"
            return Attempt(model, "busy", why, retry_after_ms=retry_ms, inflight=n, resident=resident), n, resident
        if model in self.cfg.chain:
            # This process's own count, so it is exact and cannot go stale (sum it across processes).
            self.m.inflight.labels(model).inc()
        return None, lease.inflight_before, resident

    def _cold(self, call: _Call, model: str, t: Timing, own: float, budget: float, timeout: float) -> Attempt | None:
        """The model is not loaded. Refuse it when the load would not leave time for the call, and start a warm-up,
        so it is loaded for the next request. Without the warm-up, traffic with short deadlines would abort every
        load and the model would stay cold for that traffic forever."""
        if t.cold is not None:
            if budget >= t.cold + own:
                return None
            why = f"not loaded: a cold load takes about {t.cold:.1f} s"
            if own:
                why += f" and a call about {own:.1f} s"
            why += f", more than the {budget:.1f} s left"
            retry_ms = math.ceil(t.cold * 1000)
        else:
            # No load measured yet. When the deadline is shorter than the model's own timeout, an unknown load could
            # eat the whole deadline and end the chain with a 504, while a loaded model further down sits idle. The
            # last model is still tried: refusing it would fail the request anyway.
            if budget >= timeout or not call.below:
                return None
            why = f"not loaded, and its load time is not measured yet ({budget:.1f} s left)"
            retry_ms = 0
        return Attempt(model, "cold", f"{why}; {self._warm(call, model, t.cold)}", retry_after_ms=retry_ms,
                       resident=False)

    def _warm(self, call: _Call, model: str, cold_s: float | None) -> str:
        """Load a model in the background, once across all gateway processes, and time the load, so the cold check
        has a number next time. Returns what happened, for the attempt's detail.

        Not while another model of its exclusive group is loaded, has calls in flight, is loading, or comes next
        in this request's chain. The load would unload that model or fight its load, it may be the very fallback
        this request goes to next, and its busy check cannot see a load that holds no lease."""
        try:
            for other in self.cfg.group_of(model):
                if self.catalog.resident(other) or self.leases.count(other):
                    return f"not warming it up, because loading it would unload {other}"
                if other in call.below:
                    return f"not warming it up, because {other} comes later in this request's chain and cannot " \
                           f"be loaded at the same time"
                if self.leases.claimed(f"warm:{other}"):
                    return f"not warming it up, because {other} is loading"
            if not self.leases.claim(f"warm:{model}", max(10, math.ceil((cold_s or 30.0) * 2))):
                return "a warm-up was started recently"
        except redis.RedisError:
            return "no warm-up (Redis error)"
        self.m.warmups.labels(self.label(model)).inc()
        num_ctx = self.cfg.num_ctx_for(model)

        def run():
            took = self.upstream.warm(model, num_ctx, timeout_s=max(60.0, (cold_s or 60.0) * 3))
            self.catalog.forget_resident()
            if took is not None and took > COLD_LOAD_S:
                try:
                    self.ewma.update(model, "cold", took)
                except redis.RedisError:
                    self.m.redis_errors.labels("ewma").inc()

        self.spawn(run)
        return "warming it up"

    # One attempt ---------------------------------------------------------------------------------------------------

    def _try(self, call: _Call, model: str, messages: list[dict], params: GenParams, cost: int,
             guess: int | None, exact: int | None) -> tuple[Attempt, Completion | None]:
        refusal = self._too_long(model, params.max_tokens, guess, exact)
        if refusal:
            return refusal, None
        timeout = self.cfg.timeout_for(model)
        budget = timeout
        if call.end is not None:
            left = call.end - time.monotonic()
            if left <= 0.05:
                return Attempt(model, "deadline", "the request's deadline passed before this model"), None
            budget = min(timeout, left)
        open_ms = self.breaker.open_ms(model)
        if open_ms:
            return Attempt(model, "circuit_open", retry_after_ms=open_ms), None
        refusal, inflight, resident = self._admit(call, model, budget, timeout, params.max_tokens,
                                                  int((budget + LEASE_EXTRA_S) * 1000))
        if refusal:
            return refusal, None
        try:
            return self._charged_call(call, model, messages, params, cost, budget, timeout, inflight, resident)
        finally:
            if model in self.cfg.chain:
                self.m.inflight.labels(model).dec()  # whether or not the Redis release below works
            self._safe(call, "lease_release", self.leases.release, model, call.call_id)

    def _gauge(self, model: str, take) -> None:
        if take is not None and model in self.cfg.chain:
            self.m.bucket_tokens.labels(model).set(take.tokens_left)

    def _charged_call(self, call, model, messages, params, cost, budget, timeout, inflight, resident):
        bucket = self.cfg.bucket_for(model)
        key = f"model:{model}"
        take = self.buckets.take(key, bucket, cost)
        self._gauge(model, take)
        if not take.allowed:
            # retry_after_ms is -1 when the call is bigger than this model's whole bucket: waiting never helps.
            return Attempt(model, "rate_limited", retry_after_ms=take.retry_after_ms, inflight=inflight,
                           resident=resident), None
        send, dropped = params, False
        if params.think is not None and self.catalog.can_think(model) is False:
            # Strip think for a model that cannot think. Only think true counts as dropped: think false asked for
            # no thinking, and that is what the caller gets.
            send, dropped = params.without_think(), params.think is True
        start = time.perf_counter()
        try:
            c, send, dropped = self._chat(model, messages, send, dropped, budget, start)
        except UpstreamError as e:
            return self._failed(call, model, e, start, cost, budget, timeout, inflight, resident, dropped), None
        except BaseException:
            # Anything unexpected (a bug, or an interrupt): the model's work is unknown, so give the estimate back
            # rather than leak it, and let the error surface.
            self._gauge(model, self._safe(call, "refund", self.buckets.refund, key, bucket, cost))
            raise
        return self._succeeded(call, model, c, send, cost, inflight, resident, dropped), c

    def _chat(self, model, messages, send: GenParams, dropped: bool, budget: float, start: float):
        num_ctx = self.cfg.num_ctx_for(model)
        try:
            return self.upstream.chat(model, messages, send, timeout_s=budget, num_ctx=num_ctx), send, dropped
        except UpstreamError as e:
            if e.kind != "no_think" or send.think is None:
                raise
        # Ollama says this model cannot think (its capabilities were not known yet). Retry once without think,
        # inside the same attempt, so the bucket is charged once, and remember it for later calls.
        self.catalog.mark_cannot_think(model)
        left = budget - (time.perf_counter() - start)
        if left <= 0.05:
            raise UpstreamTimeout(f"{model}: no time left to retry without think")
        asked = send.think is True
        send = send.without_think()
        return self.upstream.chat(model, messages, send, timeout_s=left, num_ctx=num_ctx), send, dropped or asked

    def _failed(self, call, model, e: UpstreamError, start, cost, budget, timeout, inflight, resident, dropped):
        ms = int((time.perf_counter() - start) * 1000)
        label = self.label(model)
        common = dict(latency_ms=ms, inflight=inflight, resident=resident, think_dropped=dropped)
        # Every failure gives the estimate back, timeouts included (work item E, decision D13). Ollama stops
        # generating when the gateway gives up (finding 2), and nothing was delivered. A call that timed out while
        # queued never ran at all. Overload is the job of the in-flight cap and the busy check; a bucket that kept
        # these charges would lock a model out of every client's traffic after a few seconds of real work.
        self._gauge(model, self._safe(call, "refund", self.buckets.refund, f"model:{model}",
                                      self.cfg.bucket_for(model), cost))
        if e.kind == "timeout":
            if resident is False:
                # The load was most likely aborted when the gateway gave up. Load the model in the background, so
                # the next request finds it ready, and time the load for the cold check.
                self._warm(call, model, None)
            if call.end is not None and budget < timeout:
                self.m.upstream_latency.labels(label, "deadline").observe(ms / 1000)
                return Attempt(model, "deadline", str(e), **common)
            self.m.upstream_latency.labels(label, "timeout").observe(ms / 1000)
            # Only a timeout on a loaded model with nothing ahead of it says the model is unhealthy. A call that
            # waited behind others, or behind a cold load, timing out is a queue problem, not a broken model.
            if inflight:
                return Attempt(model, "timeout", f"{e}; queued behind {inflight} calls", **common)
            if resident is False:
                return Attempt(model, "timeout", f"{e}; the model was loading (cold load)", **common)
            if self._safe(call, "breaker", self.breaker.failure, model):
                self.m.breaker_open.labels(label).inc()
            return Attempt(model, "timeout", str(e), **common)
        if e.kind == "error":
            if self._safe(call, "breaker", self.breaker.failure, model):
                self.m.breaker_open.labels(label).inc()
            a = Attempt(model, "error", str(e), **common)
        elif e.kind == "too_long":
            a = Attempt(model, "too_long", str(e), prompt_tokens=e.n_prompt_tokens,
                        num_ctx=e.n_ctx or self.cfg.num_ctx_for(model), exact=e.n_prompt_tokens is not None, **common)
        elif e.kind == "busy":
            a = Attempt(model, "busy", str(e), retry_after_ms=1000, **common)
        elif e.kind in ("not_found", "bad_request"):
            a = Attempt(model, e.kind, str(e), **common)
        else:
            a = Attempt(model, "unsupported", str(e), **common)
        self.m.upstream_latency.labels(label, a.outcome).observe(ms / 1000)
        return a

    def _succeeded(self, call, model, c: Completion, send: GenParams, cost, inflight, resident, dropped) -> Attempt:
        label = self.label(model)
        self._safe(call, "breaker", self.breaker.success, model)
        bucket, key = self.cfg.bucket_for(model), f"model:{model}"
        used = c.prompt_tokens + c.completion_tokens
        charged = cost
        if used and used < cost:
            self._gauge(model, self._safe(call, "refund", self.buckets.refund, key, bucket, cost - used))
            charged = used
        elif used > cost:
            # The estimate was low (numbers, code and Chinese have fewer characters per token). Charge the rest
            # even below zero. The gateway never waits for the debt: until it is repaid, calls this model's bucket
            # cannot cover go to the next model, or get a 429 with Retry-After when no model can take them.
            self._gauge(model, self._safe(call, "debt", self.buckets.charge, key, bucket, used - cost))
            charged = used
        sample = None  # seconds this call ran, without queue wait or load
        if send.format is not None and c.thinking:
            # With format set, Ollama's eval duration misses the thinking phase. The wall time is right only when
            # nothing was queued ahead of this call.
            if inflight == 0:
                sample = c.latency_s - c.load_s
        elif c.prompt_eval_s + c.eval_s > 0:
            sample = c.prompt_eval_s + c.eval_s  # run time without queue wait or load
        elif inflight == 0:
            sample = c.latency_s - c.load_s
        samples: dict[str, float] = {}
        if sample and sample > 0:
            samples["run"] = sample
            if c.completion_tokens > 0:
                samples["per_token"] = sample / c.completion_tokens
        if c.load_s > COLD_LOAD_S:
            self.catalog.forget_resident()  # this load may have unloaded another model of its group
            # A call to a model that was already loaded can still report a load of just over 1 s (up to 1.48 s in
            # the call logs). That is not a cold load, and four such samples once pulled qwen3:32b's average from
            # about 15 s to 6.9 s. So a call to a model listed as loaded measures one only above RELOAD_S: then the
            # model was unloaded after this call was admitted, for example by a model of its exclusive group.
            if resident is not True or c.load_s > RELOAD_S:
                self.m.cold_loads.labels(label).inc()
                samples["cold"] = c.load_s
        if samples:
            self._safe(call, "ewma", self.ewma.update_all, model, samples)
        self.m.upstream_latency.labels(label, "ok").observe(c.latency_s)
        self.m.tokens.labels(label, "prompt").inc(c.prompt_tokens)
        self.m.tokens.labels(label, "completion").inc(c.completion_tokens)
        # Ollama keeps generating past num_ctx by dropping the oldest tokens (context shift), silently. Flag it.
        shifted = c.prompt_tokens + c.completion_tokens > self.cfg.num_ctx_for(model)
        return Attempt(model, "ok", "context_shifted" if shifted else "", latency_ms=int(c.latency_s * 1000),
                       charged=charged, inflight=inflight, resident=resident, load_s=c.load_s,
                       queue_s=round(c.queue_s, 4), think_dropped=dropped, think_sent=send.think,
                       context_shifted=shifted)
