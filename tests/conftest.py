import os
import shutil
import socket
import subprocess
import time

import pytest
import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from gateway.upstream import Completion, GenParams, UpstreamError, UpstreamTimeout


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def redis_server():
    """A throwaway redis-server on a free port, with no persistence. GATEWISE_TEST_REDIS_SERVER picks the binary,
    so the suite can also run against the Redis 7.4 that the compose file uses."""
    exe = os.environ.get("GATEWISE_TEST_REDIS_SERVER") or shutil.which("redis-server")
    if not exe:
        pytest.skip("redis-server is not installed")
    proc, client = start_redis(exe)
    yield client
    proc.terminate()
    proc.wait(timeout=5)


def start_redis(exe: str):
    """Start redis-server on a free port and wait until it answers. The client has a timeout and no retries, so a
    server that died fails a test at once instead of hanging in redis-py's retry backoff. A port taken between
    choosing it and binding it gets another try."""
    for _ in range(3):
        port = _free_port()
        proc = subprocess.Popen([exe, "--port", str(port), "--save", "", "--appendonly", "no"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        client = redis.Redis(port=port, socket_timeout=5, socket_connect_timeout=1, retry=Retry(NoBackoff(), 0))
        for _ in range(100):
            if proc.poll() is not None:
                break
            try:
                client.ping()
                return proc, client
            except redis.ConnectionError:
                time.sleep(0.05)
        proc.kill()
        proc.wait(timeout=5)
    pytest.fail("redis-server did not start")


@pytest.fixture
def r(redis_server):
    redis_server.flushdb()
    return redis_server


class Clock:
    def __init__(self, ms: int = 1_000_000):
        self.ms = ms

    def __call__(self) -> int:
        return self.ms

    def advance(self, seconds: float) -> None:
        self.ms += int(seconds * 1000)


@pytest.fixture
def clock():
    return Clock()


SCRIPTED = {
    "error": lambda m: UpstreamError(f"{m}: HTTP 500"),
    "timeout": lambda m: UpstreamTimeout(f"{m}: no answer"),
    "busy": lambda m: UpstreamError(f"{m}: server busy", "busy"),
    "not_found": lambda m: UpstreamError(f"{m}: model '{m}' not found", "not_found"),
    "bad_request": lambda m: UpstreamError("invalid option", "bad_request"),
    "unsupported": lambda m: UpstreamError(f"{m}: does not support tools", "unsupported"),
    "too_long": lambda m: UpstreamError(f"{m}: request (5000 tokens) exceeds the available context size (4096 tokens)",
                                        "too_long", n_prompt_tokens=5000, n_ctx=4096),
}


class FakeOllama:
    """Answers per model as scripted. Each entry of `behavior` is "ok", one of SCRIPTED's names, "no_think" (refuses
    think like a model that cannot think), or a callable (model, messages, params) that returns a Completion or
    raises. Records every call. `completion` overrides fields of the Completion per model."""

    def __init__(self, behavior: dict | None = None):
        self.behavior = behavior or {}
        self.calls: list[dict] = []
        self.completion: dict[str, dict] = {}
        self.capabilities: dict[str, list[str]] = {}  # missing: /api/show cannot say
        self.tags_list: list[str] | None = ["other"]  # None: Ollama unreachable
        self.loaded: list[str] | None = None  # /api/ps; None: unknown
        self.warmed: list[tuple] = []
        self.warm_s: float | None = 0.05  # what warm() reports as the load time; None: the load failed
        self.show_calls: list[str] = []
        self.tags_calls = 0

    def chat(self, model, messages, params: GenParams, *, timeout_s, num_ctx=None):
        self.calls.append({"model": model, "max_tokens": params.max_tokens, "seed": params.seed,
                           "think": params.think, "timeout_s": timeout_s, "num_ctx": num_ctx, "params": params,
                           "messages": messages})
        what = self.behavior.get(model, "ok")
        if callable(what):
            return what(model, messages, params)
        if what == "no_think" and params.think is not None:
            raise UpstreamError(f'{model}: "{model}" does not support thinking', "no_think")
        if what in SCRIPTED:
            raise SCRIPTED[what](model)
        fields = dict(content=f"answer from {model}", prompt_tokens=10, completion_tokens=5, latency_s=0.01,
                      done_reason="stop")
        fields.update(self.completion.get(model, {}))
        return Completion(**fields)

    def show(self, model, timeout_s=2.0):
        self.show_calls.append(model)
        return self.capabilities.get(model)

    def tags(self, timeout_s=1.5):
        self.tags_calls += 1
        return self.tags_list

    def ps(self, timeout_s=0.5):
        return self.loaded

    def warm(self, model, num_ctx, timeout_s=300.0):
        self.warmed.append((model, num_ctx))
        return self.warm_s


@pytest.fixture
def fake():
    return FakeOllama()
