"""The Flask app: an OpenAI style /v1/chat/completions in front of Ollama, plus /metrics and /healthz.

Experiment headers (all optional, written to the call log only):
  X-Client-Id       whose bucket the request spends (default "anonymous")
  X-Deadline-Ms     the most time the whole request may take, fallbacks included
  X-Prompt-Id       which prompt this call uses
  X-Prompt-Version  which version of that prompt
  X-Experiment      the experiment run this call belongs to
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid

import redis
import requests
from flask import Flask, Response, jsonify, request
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .bucket import Breaker, Buckets
from .calllog import CallLog
from .config import Config, from_env
from .metrics import Metrics
from .router import NoModelAnswered, Router
from .upstream import Ollama


def create_app(cfg: Config | None = None, *, r: redis.Redis | None = None, upstream: Ollama | None = None,
               metrics: Metrics | None = None, clock_ms=None, log_bodies: bool = False) -> Flask:
    cfg = cfg or from_env()
    r = r or redis.Redis.from_url(cfg.redis_url)
    upstream = upstream or Ollama(cfg.ollama_url)
    m = metrics or Metrics()
    m.prime(cfg.chain)
    buckets = Buckets(r, cfg.key_prefix, clock_ms)
    breaker = Breaker(r, cfg.key_prefix, cfg.breaker_failures, cfg.breaker_window_s, cfg.breaker_cooldown_s)
    router = Router(cfg, buckets, breaker, upstream, m)
    calls = CallLog(cfg.call_log_path)

    app = Flask(__name__)
    app.config.update(GATEWISE=cfg, ROUTER=router, METRICS=m)

    def bad(msg: str, code: int = 400):
        return jsonify({"error": {"message": msg, "type": "invalid_request_error"}}), code

    @app.post("/v1/chat/completions")
    def chat():
        t0 = time.perf_counter()
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return bad("the body must be a JSON object")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages or not all(isinstance(x, dict) for x in messages):
            return bad("messages must be a non-empty list of objects")
        if body.get("stream"):
            return bad("streaming is not supported")
        try:
            max_tokens = int(body.get("max_tokens") or cfg.default_max_tokens)
            temperature = None if body.get("temperature") is None else float(body["temperature"])
            seed = None if body.get("seed") is None else int(body["seed"])
            deadline_ms = request.headers.get("X-Deadline-Ms")
            deadline_s = int(deadline_ms) / 1000 if deadline_ms else None
        except (TypeError, ValueError):
            return bad("max_tokens, temperature, seed and X-Deadline-Ms must be numbers")
        think = body.get("think")
        if think is not None and not isinstance(think, bool):
            return bad("think must be true or false")
        requested = body.get("model") or "auto"
        client = request.headers.get("X-Client-Id", "anonymous")
        call_id = uuid.uuid4().hex
        record = {
            "ts": time.time(), "call_id": call_id, "client": client, "requested": requested,
            "prompt_id": request.headers.get("X-Prompt-Id"), "prompt_version": request.headers.get("X-Prompt-Version"),
            "experiment": request.headers.get("X-Experiment"),
            "messages_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
            "params": {"max_tokens": max_tokens, "temperature": temperature, "seed": seed, "think": think,
                       "deadline_ms": int(deadline_s * 1000) if deadline_s else None},
        }
        if log_bodies:
            record["messages"] = messages

        if not buckets.take(f"client:{client}", cfg.client_bucket, 1).allowed:
            m.client_rejected.inc()
            m.requests.labels("none", "client_limited").inc()
            calls.write({**record, "status": 429, "outcome": "client_limited", "attempts": []})
            resp = jsonify({"error": {"message": "this client is over its request limit", "type": "rate_limit"}})
            return resp, 429, {"Retry-After": "1"}

        try:
            routed = router.route(requested, messages, max_tokens=max_tokens, temperature=temperature, seed=seed,
                                  think=think, deadline_s=deadline_s)
        except NoModelAnswered as e:
            status = 413 if e.too_large else 429 if e.only_capacity else 504 if e.deadline_hit else 502
            outcome = {413: "too_large", 429: "capacity", 504: "deadline", 502: "upstream_error"}[status]
            m.requests.labels("none", outcome).inc()
            calls.write({**record, "status": status, "outcome": outcome,
                         "attempts": [a.as_dict() for a in e.attempts],
                         "latency_ms": int((time.perf_counter() - t0) * 1000)})
            headers = {"Retry-After": str(e.retry_after_s)} if status == 429 else {}
            return jsonify({"error": {"message": str(e), "type": outcome},
                            "gateway": {"call_id": call_id, "attempts": [a.as_dict() for a in e.attempts]}}), status, headers

        c = routed.completion
        elapsed = time.perf_counter() - t0
        fell_back = len(routed.attempts) > 1
        outcome = "fallback" if fell_back else "ok"
        m.requests.labels(routed.model, outcome).inc()
        m.latency.labels(routed.model).observe(elapsed)
        attempts = [a.as_dict() for a in routed.attempts]
        out = {**record, "status": 200, "outcome": outcome, "served": routed.model, "attempts": attempts,
               "latency_ms": int(elapsed * 1000),
               "usage": {"prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens},
               "done_reason": c.done_reason}
        if log_bodies:
            out["response"] = c.content
        calls.write(out)
        return jsonify({
            "id": f"chatcmpl-{call_id}", "object": "chat.completion", "created": int(record["ts"]),
            "model": routed.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": c.content},
                         "finish_reason": "length" if c.done_reason == "length" else "stop"}],
            "usage": {"prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens,
                      "total_tokens": c.prompt_tokens + c.completion_tokens},
            "gateway": {"call_id": call_id, "requested": requested, "served_model": routed.model,
                        "fallback": fell_back, "attempts": attempts},
        })

    @app.get("/metrics")
    def metrics_view():
        return Response(generate_latest(m.registry), mimetype=CONTENT_TYPE_LATEST)

    @app.get("/healthz")
    def health():
        out = {"redis": False, "ollama": False}
        try:
            out["redis"] = bool(r.ping())
        except redis.RedisError:
            pass
        try:
            out["ollama"] = requests.get(f"{cfg.ollama_url}/api/tags", timeout=2).ok
        except requests.RequestException:
            pass
        return jsonify(out), 200 if all(out.values()) else 503

    return app
