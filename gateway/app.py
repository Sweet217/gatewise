"""The Flask app: an OpenAI style /v1/chat/completions in front of Ollama, plus /v1/models, /metrics and /healthz.

Experiment headers (all optional, written to the call log only):
  X-Client-Id       whose bucket the request spends (default "anonymous")
  X-Deadline-Ms     the most time the whole request may take, fallbacks included
  X-Prompt-Id       which prompt this call uses
  X-Prompt-Version  which version of that prompt
  X-Experiment      the experiment run this call belongs to

Every error the app gives is JSON in OpenAI's error shape, including 404, 405, 413 and crashes (/healthz answers
with its own report), because OpenAI clients cannot parse an HTML error page. Every chat request the app sees writes
one call log line, refusals and crashes included, because the paper's analysis reads the call log and a request
missing from it is invisible.

Bodies over the size limit: one less than 64 KiB over GATEWISE_MAX_BODY_BYTES gets the JSON 413 and a call log line.
A larger one is refused by waitress with a plain-text 413 before the gateway sees it, so it is not logged or counted
(see __main__.py).
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid

import redis
from flask import Flask, Response, g, jsonify, request
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from redis.backoff import NoBackoff
from redis.retry import Retry
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from .bucket import Breaker, Buckets
from .calllog import CallLog
from .catalog import Catalog, ModelListUnavailable
from .config import Config, from_env
from .inflight import Ewma, Leases
from .metrics import Metrics
from .router import ClientGone, NoModelAnswered, Router
from .upstream import Completion, Ollama
from .validate import BadRequest, parse_body, parse_chat

HTTP_CODES = {404: "not_found", 405: "method_not_allowed", 413: "request_too_large"}


def make_redis(cfg: Config) -> redis.Redis:
    """No retries and a short timeout. redis-py's default is a 5 s socket timeout, so a paused Redis would hold
    every request for 5 s before failing."""
    t = cfg.redis_timeout_s
    return redis.Redis.from_url(cfg.redis_url, socket_timeout=t, socket_connect_timeout=t,
                                retry=Retry(NoBackoff(), 0))


def thread_warning(cfg: Config) -> str | None:
    """Every waiting call holds a waitress thread. With fewer threads than in-flight slots, requests queue inside
    waitress, where neither the deadline nor the busy check can see them, and /metrics scrapes time out."""
    slots = sum(cfg.max_inflight_for(m) for m in cfg.chain)
    if cfg.threads < slots + 8:
        return (f"GATEWISE_THREADS is {cfg.threads}, but the chain's in-flight caps add up to {slots}; use at least "
                f"{slots + 8} so requests and /metrics do not wait for a free thread")
    return None


def finish_reason(c: Completion, context_shifted: bool) -> str:
    # An empty answer after thinking means max_tokens ran out in the thinking phase.
    if c.done_reason == "length" or context_shifted or (not c.content.strip() and c.thinking):
        return "length"
    return "stop"


def create_app(cfg: Config | None = None, *, r: redis.Redis | None = None, upstream: Ollama | None = None,
               metrics: Metrics | None = None, clock_ms=None, log_bodies: bool = False, spawn=None) -> Flask:
    cfg = cfg or from_env()
    r = r or make_redis(cfg)
    upstream = upstream or Ollama(cfg.ollama_url, pool_size=cfg.threads)
    m = metrics or Metrics()
    m.prime(cfg.chain)
    buckets = Buckets(r, cfg.key_prefix, clock_ms)
    breaker = Breaker(r, cfg.key_prefix, cfg.breaker_failures, cfg.breaker_window_s, cfg.breaker_cooldown_s)
    catalog = Catalog(upstream)
    extra = {"spawn": spawn} if spawn else {}
    # Leases and timings describe the shared Ollama, so they use the shared prefix (see config.shared_prefix).
    router = Router(cfg, buckets, breaker, upstream, m, leases=Leases(r, cfg.shared_prefix, clock_ms),
                    ewma=Ewma(r, cfg.shared_prefix), catalog=catalog, **extra)
    calls = CallLog(cfg.call_log_path, on_error=m.calllog_errors.inc)

    app = Flask(__name__)
    app.config.update(GATEWISE=cfg, ROUTER=router, METRICS=m, CATALOG=catalog, MAX_CONTENT_LENGTH=cfg.max_body_bytes)

    def error(status: int, message: str, type_: str, code: str | None = None, param: str | None = None,
              headers: dict | None = None, gateway: dict | None = None):
        body: dict = {"error": {"message": message, "type": type_, "code": code, "param": param}}
        if gateway:
            body["gateway"] = gateway
        return jsonify(body), status, headers or {}

    @app.errorhandler(HTTPException)
    def http_error(e: HTTPException):
        return error(e.code or 500, e.description or e.name, "invalid_request_error", HTTP_CODES.get(e.code))

    @app.errorhandler(Exception)
    def internal_error(e: Exception):
        app.logger.exception("unhandled error")
        m.requests.labels("none", "internal_error").inc()
        finish = g.get("gatewise_finish")
        if finish is not None and not g.get("gatewise_logged"):
            # A crash in the chat route: still one call log line, so the request is not missing from the record.
            finish(500, "internal_error", error=e.__class__.__name__)
        return error(500, "the gateway hit an internal error", "internal_error", "internal_error")

    @app.post("/v1/chat/completions")
    def chat():
        t0 = time.perf_counter()
        call_id = uuid.uuid4().hex
        client = request.headers.get("X-Client-Id", "anonymous")
        record: dict = {
            "ts": time.time(), "call_id": call_id, "client": client,
            "prompt_id": request.headers.get("X-Prompt-Id"), "prompt_version": request.headers.get("X-Prompt-Version"),
            "experiment": request.headers.get("X-Experiment"),
        }

        def finish(status: int, outcome: str, **fields) -> None:
            g.gatewise_logged = True
            calls.write({**record, "status": status, "outcome": outcome,
                         "latency_ms": int((time.perf_counter() - t0) * 1000), **fields})

        g.gatewise_finish = finish
        body = None
        try:
            if len(client) > 200:
                raise BadRequest("X-Client-Id is longer than 200 characters", "X-Client-Id")
            body = parse_body(request.get_data())
            req = parse_chat(body, request.headers, cfg)
        except RequestEntityTooLarge:
            # Flask raises this while reading the body. Caught here, not in the generic handler, so it is logged
            # and counted like every other refusal.
            message = f"the body is larger than {cfg.max_body_bytes} bytes (GATEWISE_MAX_BODY_BYTES)"
            m.requests.labels("none", "body_too_large").inc()
            finish(413, "body_too_large", attempts=[], error=message)
            return error(413, message, "invalid_request_error", "request_too_large", gateway={"call_id": call_id})
        except BadRequest as e:
            m.requests.labels("none", "invalid_request").inc()
            extra_fields: dict = {"error": str(e), "param": e.param}
            if isinstance(body, dict):
                if isinstance(body.get("model"), str):
                    extra_fields["requested"] = body["model"][:200]
                if isinstance(body.get("messages"), list):
                    raw = json.dumps(body["messages"], sort_keys=True).encode()
                    extra_fields["messages_sha256"] = hashlib.sha256(raw).hexdigest()
                    if log_bodies:
                        extra_fields["messages"] = body["messages"]
            finish(400, "invalid_request", attempts=[], **extra_fields)
            return error(400, str(e), "invalid_request_error", e.code, e.param, gateway={"call_id": call_id})

        record.update(requested=req.model, messages_sha256=req.sha256(), params=req.log_params())
        if log_bodies:
            record["messages"] = req.messages

        model = req.model
        if model != "auto" and model not in cfg.chain:
            # Checked before any bucket, lease or labeled metric, so random names create nothing.
            try:
                resolved = catalog.resolve(model)
            except ModelListUnavailable as e:
                m.requests.labels("none", "upstream_error").inc()
                finish(502, "upstream_error", attempts=[], error=str(e))
                return error(502, f"{e}, so the model {model} cannot be checked", "upstream_error",
                             "upstream_unreachable", "model", gateway={"call_id": call_id})
            if resolved is None:
                m.requests.labels("none", "model_not_found").inc()
                finish(404, "model_not_found", attempts=[])
                return error(404, f"the model {model} does not exist", "invalid_request_error", "model_not_found",
                             "model", gateway={"call_id": call_id})
            model = resolved

        def unavailable(op: str, attempts=(), redis_errors=()):
            m.redis_errors.labels(op).inc()
            m.requests.labels("none", "gateway_unavailable").inc()
            done = [a.as_dict() for a in attempts]
            notes = {"redis_errors": list(redis_errors)} if redis_errors else {}
            finish(503, "gateway_unavailable", attempts=done, **notes)
            gateway: dict = {"call_id": call_id}
            if done:
                gateway["attempts"] = done
            return error(503, "the gateway's Redis is unavailable", "gateway_unavailable", "gateway_unavailable",
                         headers={"Retry-After": "1"}, gateway=gateway)

        try:
            take = buckets.take(f"client:{client}", cfg.client_bucket, 1)
        except redis.RedisError:
            return unavailable("client_bucket")
        if not take.allowed:
            m.client_rejected.inc()
            m.requests.labels("none", "client_limited").inc()
            finish(429, "client_limited", attempts=[])
            wait_ms = max(1000, take.retry_after_ms)
            return error(429, "this client is over its request limit", "rate_limit", "rate_limit_exceeded",
                         headers={"Retry-After": str(-(-wait_ms // 1000)), "retry-after-ms": str(wait_ms)},
                         gateway={"call_id": call_id})

        gone = request.environ.get("waitress.client_disconnected") or (lambda: False)
        try:
            routed = router.route(model, req.messages, req.params, call_id=call_id, deadline_s=req.deadline_s,
                                  client_gone=gone)
        except redis.RedisError as e:
            # Only reached when Redis failed before any model answered: after an answer, Redis writes are best
            # effort, so a finished answer is never thrown away (the client would retry and redo the work). A
            # model may still have run (and failed) before Redis went away, so its attempt stays on record.
            return unavailable("admit", getattr(e, "attempts", ()), getattr(e, "redis_errors", ()))
        except ClientGone as e:
            m.requests.labels("none", "client_gone").inc()
            finish(499, "client_gone", attempts=[a.as_dict() for a in e.attempts])
            return error(499, "the client closed the connection", "client_gone", "client_gone")
        except NoModelAnswered as e:
            v = e.verdict()
            m.requests.labels("none", v.outcome).inc()
            m.latency.labels("none").observe(time.perf_counter() - t0)
            attempts = [a.as_dict() for a in e.attempts]
            notes = {"redis_errors": e.redis_errors} if e.redis_errors else {}
            finish(v.status, v.outcome, attempts=attempts, error=v.message, **notes)
            return error(v.status, v.message, v.type, v.code, v.param, v.headers,
                         gateway={"call_id": call_id, "attempts": attempts, **v.extra})

        c = routed.completion
        last = routed.attempts[-1]
        attempts = [a.as_dict() for a in routed.attempts]
        fell_back = len(routed.attempts) > 1
        finish_r = finish_reason(c, last.context_shifted)
        usage = {"prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens}
        out: dict = {"served": routed.model, "attempts": attempts, "usage": usage, "done_reason": c.done_reason,
                     "finish_reason": finish_r, "think_sent": last.think_sent}
        if c.usage_estimated:
            out["usage_estimated"] = True
        if routed.redis_errors:
            out["redis_errors"] = routed.redis_errors
        if log_bodies:
            out["response"] = c.content
            if c.thinking:
                out["thinking"] = c.thinking
        if gone():
            # Nobody will read this answer. Record what happened, so the log does not claim a 200.
            m.requests.labels("none", "client_gone").inc()
            finish(499, "client_gone", **out)
            return error(499, "the client closed the connection", "client_gone", "client_gone")
        outcome = "fallback" if fell_back else "ok"
        label = router.label(routed.model)
        m.requests.labels(label, outcome).inc()
        m.latency.labels(label).observe(time.perf_counter() - t0)
        finish(200, outcome, **out)
        message = {"role": "assistant", "content": c.content}
        if c.thinking:
            message["reasoning_content"] = c.thinking
        return jsonify({
            "id": f"chatcmpl-{call_id}", "object": "chat.completion", "created": int(record["ts"]),
            "model": routed.model,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_r}],
            "usage": {**usage, "total_tokens": c.prompt_tokens + c.completion_tokens},
            "gateway": {"call_id": call_id, "requested": req.model, "served_model": routed.model,
                        "fallback": fell_back, "attempts": attempts},
        })

    @app.get("/v1/models")
    def models():
        names = list(cfg.chain)
        names += [t for t in catalog.tags() or [] if t not in names]
        return jsonify({"object": "list", "data": [{"id": n, "object": "model", "created": 0, "owned_by": "ollama"}
                                                   for n in names]})

    @app.get("/metrics")
    def metrics_view():
        return Response(generate_latest(m.registry), mimetype=CONTENT_TYPE_LATEST)

    @app.get("/healthz")
    def health():
        out: dict = {"redis": False, "ollama": False, "models": {}}
        try:
            out["redis"] = bool(r.ping())
        except redis.RedisError:
            pass
        # Ollama is asked on every check, not answered from the cache: a list cached before Ollama went down would
        # report it as up.
        tags = catalog.tags(fresh=True, timeout_s=2.0)
        out["ollama"] = tags is not None
        for model in cfg.chain:
            present = tags is not None and (model in tags or f"{model}:latest" in tags)
            try:
                open_ = breaker.is_open(model) if out["redis"] else None
            except redis.RedisError:
                open_ = None
            out["models"][model] = {"present": present, "breaker_open": open_}
        # Open breakers are reported but do not fail the check: they heal on their own, and a probe that restarts
        # the gateway on them would only make things worse.
        ok = out["redis"] and out["ollama"] and any(v["present"] for v in out["models"].values())
        return jsonify(out), 200 if ok else 503

    return app
