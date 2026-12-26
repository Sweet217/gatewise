import shutil
import socket
import subprocess
import time

import pytest
import redis

from gateway.upstream import Completion, UpstreamError, UpstreamTimeout


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def redis_server():
    """A throwaway redis-server on a free port, with no persistence."""
    exe = shutil.which("redis-server")
    if not exe:
        pytest.skip("redis-server is not installed")
    port = _free_port()
    proc = subprocess.Popen([exe, "--port", str(port), "--save", "", "--appendonly", "no"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    client = redis.Redis(port=port)
    for _ in range(50):
        try:
            client.ping()
            break
        except redis.ConnectionError:
            time.sleep(0.05)
    yield client
    proc.terminate()
    proc.wait(timeout=5)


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


class FakeOllama:
    """Answers per model as scripted: "ok", "error" or "timeout". Records every call."""

    def __init__(self, behaviour: dict[str, str] | None = None):
        self.behaviour = behaviour or {}
        self.calls: list[dict] = []

    def chat(self, model, messages, *, max_tokens, temperature, seed, think, timeout_s, num_ctx=None):
        self.calls.append({"model": model, "max_tokens": max_tokens, "seed": seed, "think": think,
                           "timeout_s": timeout_s, "num_ctx": num_ctx})
        what = self.behaviour.get(model, "ok")
        if what == "error":
            raise UpstreamError(f"{model}: HTTP 500")
        if what == "timeout":
            raise UpstreamTimeout(f"{model}: no answer")
        return Completion(content=f"answer from {model}", prompt_tokens=10, completion_tokens=5, latency_s=0.01,
                          done_reason="stop")


@pytest.fixture
def fake():
    return FakeOllama()
