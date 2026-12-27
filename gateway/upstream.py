"""The call to Ollama's native chat API (not its OpenAI shim), so options such as seed and Qwen3's think flag are explicit.

This module also sorts Ollama's errors by cause, because the cause decides what the router does: a model that is
broken counts toward its breaker, a model that is only the wrong fit (prompt too long, no thinking support, not
pulled) is skipped without blame, and a request that is wrong ends the chain.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, replace

import requests
from requests.adapters import HTTPAdapter


class UpstreamError(Exception):
    """The model could not answer. `kind` says why:

    error        5xx, connection error or a reply that is not valid JSON: the model is broken (breaker, fallback)
    timeout      no answer in time
    busy         Ollama's queue is full (HTTP 503): try another model
    too_long     the prompt does not fit this model's context window (n_prompt_tokens, n_ctx when Ollama says)
    no_think     this model cannot think
    unsupported  this model lacks some other feature the request needs
    not_found    the model is not pulled
    bad_request  Ollama refused the request itself: no other model would take it either
    """

    def __init__(self, message: str, kind: str = "error", *, n_prompt_tokens: int | None = None,
                 n_ctx: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.n_prompt_tokens = n_prompt_tokens
        self.n_ctx = n_ctx


class UpstreamTimeout(UpstreamError):
    def __init__(self, message: str):
        super().__init__(message, "timeout")


@dataclass(frozen=True)
class GenParams:
    """What the client asked the model to do, already validated."""

    max_tokens: int
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None
    stop: tuple[str, ...] | None = None
    format: str | dict | None = None  # "json" or a JSON schema
    think: bool | None = None

    def without_think(self) -> "GenParams":
        return replace(self, think=None)


@dataclass
class Completion:
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    done_reason: str
    thinking: str = ""
    # Ollama's own durations, in seconds. load is 0.1 s warm and several seconds cold; the queue wait is what is
    # left of total after load, prompt eval and eval.
    load_s: float = 0.0
    prompt_eval_s: float = 0.0
    eval_s: float = 0.0
    total_s: float = 0.0
    usage_estimated: bool = False  # True when the thinking tokens were estimated from its length

    @property
    def queue_s(self) -> float:
        if not self.total_s:
            return 0.0
        return max(0.0, self.total_s - self.load_s - self.prompt_eval_s - self.eval_s)


_CTX = re.compile(r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)")


def _error_detail(text: str) -> tuple[str, dict]:
    """Ollama's error message and, when it wraps the runner's JSON error in a string, that object.
    Example: {"error": "{\\"error\\":{\\"type\\":\\"exceed_context_size_error\\",\\"n_prompt_tokens\\":18918,...}}"}"""
    try:
        err = json.loads(text).get("error", text)
    except (ValueError, AttributeError):
        return text, {}
    inner: dict = {}
    if isinstance(err, str):
        try:
            parsed = json.loads(err)
            inner = parsed if isinstance(parsed, dict) else {}
        except ValueError:
            pass
    elif isinstance(err, dict):
        inner = err
    if isinstance(inner.get("error"), dict):
        inner = inner["error"]
    message = inner.get("message") if isinstance(inner.get("message"), str) else err if isinstance(err, str) else text
    return message, inner


def classify_error(model: str, status: int, text: str) -> UpstreamError:
    message, inner = _error_detail(text)
    if status == 404:
        return UpstreamError(f"{model}: {message}", "not_found")
    if status == 503:
        return UpstreamError(f"{model}: {message}", "busy")
    if 400 <= status < 500:
        match = _CTX.search(message)
        if inner.get("type") == "exceed_context_size_error" or match:
            n_prompt = inner.get("n_prompt_tokens") or (int(match.group(1)) if match else None)
            n_ctx = inner.get("n_ctx") or (int(match.group(2)) if match else None)
            return UpstreamError(f"{model}: {message}", "too_long", n_prompt_tokens=n_prompt, n_ctx=n_ctx)
        if "does not support thinking" in message:
            return UpstreamError(f"{model}: {message}", "no_think")
        if "does not support" in message:
            return UpstreamError(f"{model}: {message}", "unsupported")
        return UpstreamError(message, "bad_request")
    return UpstreamError(f"{model}: HTTP {status} {message[:200]}")


def _seconds(ns) -> float:
    return round(float(ns or 0) / 1e9, 4)


class Ollama:
    def __init__(self, base_url: str, session: requests.Session | None = None, pool_size: int = 32):
        self.base_url = base_url.rstrip("/")
        if session is None:
            # requests keeps only 10 connections per host by default; with more threads than that, every burst
            # opens extra connections and logs "Connection pool is full". Keep as many as there are threads.
            session = requests.Session()
            adapter = HTTPAdapter(pool_connections=4, pool_maxsize=max(10, pool_size))
            session.mount("http://", adapter)
            session.mount("https://", adapter)
        self.session = session

    def chat(self, model: str, messages: list[dict], params: GenParams, *, timeout_s: float,
             num_ctx: int | None = None) -> Completion:
        options: dict = {"num_predict": params.max_tokens}
        if num_ctx:
            options["num_ctx"] = num_ctx
        for key in ("temperature", "top_p", "top_k", "seed"):
            if getattr(params, key) is not None:
                options[key] = getattr(params, key)
        if params.stop:
            options["stop"] = list(params.stop)
        # truncate false: a prompt longer than num_ctx is refused with an exact token count, instead of being cut
        # silently (Ollama's default keeps only about num_ctx / 2 tokens, and the system message is lost first).
        body: dict = {"model": model, "messages": messages, "stream": False, "truncate": False, "options": options}
        if params.think is not None:
            body["think"] = params.think
        if params.format is not None:
            body["format"] = params.format
        start = time.perf_counter()
        try:
            resp = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=timeout_s)
        except requests.Timeout as e:
            raise UpstreamTimeout(f"{model}: no answer in {timeout_s:.1f} s") from e
        except requests.exceptions.InvalidJSONError as e:
            # The gateway could not encode the request (validation should make this impossible): not the model's fault.
            raise UpstreamError(f"the request could not be encoded: {e}", "bad_request") from e
        except requests.RequestException as e:
            raise UpstreamError(f"{model}: {e.__class__.__name__}") from e
        latency = time.perf_counter() - start
        if resp.status_code != 200:
            raise classify_error(model, resp.status_code, resp.text)
        try:
            data = resp.json()
            msg = data.get("message") or {}
            content = msg.get("content") or ""
            thinking = msg.get("thinking") or ""
            if not isinstance(content, str) or not isinstance(thinking, str):
                raise TypeError("message content is not text")
            prompt_tokens = int(data.get("prompt_eval_count") or 0)
            completion_tokens = int(data.get("eval_count") or 0)
            c = Completion(content=content, thinking=thinking, prompt_tokens=prompt_tokens,
                           completion_tokens=completion_tokens, latency_s=latency,
                           done_reason=str(data.get("done_reason") or ""), load_s=_seconds(data.get("load_duration")),
                           prompt_eval_s=_seconds(data.get("prompt_eval_duration")),
                           eval_s=_seconds(data.get("eval_duration")), total_s=_seconds(data.get("total_duration")))
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            raise UpstreamError(f"{model}: bad response ({e.__class__.__name__})") from e
        if params.format is not None and thinking:
            # With format set, Ollama's eval_count covers only the constrained answer (8 tokens instead of 173 for
            # the same thinking, measured). Move an estimate of the thinking tokens from prompt to completion, so
            # completion tokens are not undercounted by about 95 percent. The total stays as Ollama counted it.
            est = min(c.prompt_tokens, round(len(thinking) / 4))
            c.completion_tokens += est
            c.prompt_tokens -= est
            c.usage_estimated = True
        return c

    def show(self, model: str, timeout_s: float = 2.0) -> list[str] | None:
        """The model's capabilities (for example ["completion", "thinking"]), or None when Ollama cannot say."""
        try:
            resp = self.session.post(f"{self.base_url}/api/show", json={"model": model}, timeout=timeout_s)
            if resp.status_code != 200:
                return None
            caps = resp.json().get("capabilities")
        except (requests.RequestException, ValueError, AttributeError):
            return None
        return [str(c) for c in caps] if isinstance(caps, list) else None

    def _names(self, path: str, timeout_s: float) -> list[str] | None:
        try:
            resp = self.session.get(f"{self.base_url}{path}", timeout=timeout_s)
            if resp.status_code != 200:
                return None
            return [str(m.get("name") or m.get("model")) for m in resp.json().get("models") or []]
        except (requests.RequestException, ValueError, AttributeError):
            return None

    def tags(self, timeout_s: float = 1.5) -> list[str] | None:
        """Every model pulled into Ollama, or None when Ollama cannot be reached."""
        return self._names("/api/tags", timeout_s)

    def ps(self, timeout_s: float = 0.5) -> list[str] | None:
        """The models loaded in memory right now, or None when Ollama cannot be reached."""
        return self._names("/api/ps", timeout_s)

    def warm(self, model: str, num_ctx: int | None, timeout_s: float = 300.0) -> float | None:
        """Load a model without generating: a chat call with no messages. It uses the same num_ctx as real calls,
        or the next real call would load the model again with a different context size. Returns the seconds it
        took (what a cold call would have waited), or None when the load failed."""
        body: dict = {"model": model, "messages": [], "stream": False}
        if num_ctx:
            body["options"] = {"num_ctx": num_ctx}
        start = time.perf_counter()
        try:
            ok = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=timeout_s).status_code == 200
        except requests.RequestException:
            return None
        return time.perf_counter() - start if ok else None
