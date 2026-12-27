"""Item I and the Redis findings: a JSON 503 when Redis fails before any model answered, and a finished answer is
never thrown away when Redis fails after it."""

import json
import os
import shutil
import socket
import time

import pytest
import redis

from conftest import start_redis
from gateway.app import create_app, make_redis
from gateway.bucket import Breaker
from gateway.config import Bucket, Config
from gateway.metrics import Metrics
from gateway.upstream import Completion, UpstreamError
from test_gateway import CHAIN, MSGS, metric


def app_on(redis_url, fake, tmp_path, **cfg):
    config = Config(chain=CHAIN, call_log_path=str(tmp_path / "calls.jsonl"), key_prefix="t", shared_prefix="t",
                    redis_url=redis_url, client_bucket=Bucket(capacity=100, refill_per_s=100), **cfg)
    m = Metrics()
    app = create_app(config, r=make_redis(config), upstream=fake, metrics=m, spawn=lambda fn: fn())
    return app.test_client(), m, tmp_path / "calls.jsonl"


@pytest.fixture
def hung_redis():
    """A socket that accepts connections and never answers, like a paused or swapping Redis."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(16)
    yield f"redis://127.0.0.1:{s.getsockname()[1]}/0"
    s.close()


def test_a_hung_redis_gives_a_json_503_quickly(hung_redis, fake, tmp_path):
    c, m, log = app_on(hung_redis, fake, tmp_path)
    t = time.perf_counter()
    res = c.post("/v1/chat/completions", json={"messages": MSGS})
    assert time.perf_counter() - t < 2
    assert res.status_code == 503 and res.get_json()["error"]["type"] == "gateway_unavailable"
    assert fake.calls == []
    assert metric(m, "gatewise_requests_total", {"served_model": "none", "outcome": "gateway_unavailable"}) == 1
    assert metric(m, "gatewise_redis_errors_total", {"op": "client_bucket"}) == 1
    assert json.loads(log.read_text())["outcome"] == "gateway_unavailable"


def test_metrics_and_healthz_work_while_redis_is_down(hung_redis, fake, tmp_path):
    c, m, _ = app_on(hung_redis, fake, tmp_path)
    assert c.get("/metrics").status_code == 200
    t = time.perf_counter()
    res = c.get("/healthz")
    assert time.perf_counter() - t < 2
    assert res.status_code == 503 and res.get_json()["redis"] is False


def test_redis_failing_after_the_answer_still_returns_it(r, clock, fake, tmp_path, monkeypatch):
    def broken(self, model):
        raise redis.TimeoutError("Timeout reading from socket")

    monkeypatch.setattr(Breaker, "success", broken)
    from test_gateway import make
    c, m, log = make(r, clock, fake, tmp_path)
    res = c.post("/v1/chat/completions", json={"messages": MSGS, "max_tokens": 20})
    assert res.status_code == 200 and res.get_json()["model"] == "big"
    assert metric(m, "gatewise_redis_errors_total", {"op": "breaker"}) == 1
    assert json.loads(log.read_text())["redis_errors"] == ["breaker"]


def test_redis_dying_while_the_model_generates_keeps_the_answer_and_the_log_line(fake, tmp_path):
    exe = os.environ.get("GATEWISE_TEST_REDIS_SERVER") or shutil.which("redis-server")
    if not exe:
        pytest.skip("redis-server is not installed")
    proc, probe = start_redis(exe)
    port = probe.connection_pool.connection_kwargs["port"]
    try:
        def answer_then_kill(model, messages, params):
            proc.terminate()
            proc.wait(5)
            return Completion(content="done", prompt_tokens=10, completion_tokens=5, latency_s=0.5,
                              done_reason="stop")

        fake.behaviour = {"big": answer_then_kill}
        c, m, log = app_on(f"redis://127.0.0.1:{port}/0", fake, tmp_path)
        res = c.post("/v1/chat/completions", json={"messages": MSGS, "max_tokens": 20})
        assert res.status_code == 200 and res.get_json()["choices"][0]["message"]["content"] == "done"
        assert len(fake.calls) == 1
        (line,) = log.read_text().splitlines()
        rec = json.loads(line)
        assert rec["status"] == 200 and "lease_release" in rec["redis_errors"]
        assert metric(m, "gatewise_redis_errors_total", {"op": "lease_release"}) == 1
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(5)


def test_redis_dying_after_a_model_failed_keeps_that_attempt_on_record(fake, tmp_path):
    # RD-1: big runs and fails while Redis dies, then mid's breaker check hits the dead Redis. The 503 and the call
    # log used to show no attempt at all, as if no model had been called.
    exe = os.environ.get("GATEWISE_TEST_REDIS_SERVER") or shutil.which("redis-server")
    if not exe:
        pytest.skip("redis-server is not installed")
    proc, probe = start_redis(exe)
    port = probe.connection_pool.connection_kwargs["port"]
    try:
        def fail_after_kill(model, messages, params):
            proc.terminate()
            proc.wait(5)
            raise UpstreamError(f"{model}: HTTP 500")

        fake.behaviour = {"big": fail_after_kill}
        c, m, log = app_on(f"redis://127.0.0.1:{port}/0", fake, tmp_path)
        res = c.post("/v1/chat/completions", json={"messages": MSGS, "max_tokens": 20})
        assert res.status_code == 503 and [x["model"] for x in fake.calls] == ["big"]
        assert [a["model"] for a in res.get_json()["gateway"]["attempts"]] == ["big"]
        (line,) = log.read_text().splitlines()
        rec = json.loads(line)
        assert rec["outcome"] == "gateway_unavailable" and [a["outcome"] for a in rec["attempts"]] == ["error"]
        assert "refund" in rec["redis_errors"] and "lease_release" in rec["redis_errors"]
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(5)


def test_a_lost_reply_to_the_lease_acquire_does_not_leak_the_lease(r, clock, fake, tmp_path, monkeypatch):
    # RD-2: Redis ran the acquire script, but the reply came after the socket timeout. The lease used to stay for
    # the attempt's timeout plus 30 s (150 s), and with a cap of 1 the model looked busy with nothing running.
    from gateway.inflight import Leases
    from test_gateway import make, post

    real, lost = Leases._run, []

    def late_reply(self, mode, model, call_id="", limit=0, lease_ms=0):
        out = real(self, mode, model, call_id, limit, lease_ms)
        if mode == "acquire" and not lost:
            lost.append(model)
            raise redis.TimeoutError("Timeout reading from socket")
        return out

    monkeypatch.setattr(Leases, "_run", late_reply)
    c, m, log = make(r, clock, fake, tmp_path, max_inflight={"big": 1})
    assert post(c).status_code == 503
    assert r.zcard("t:inflight:big") == 0
    assert [a["outcome"] for a in post(c).get_json()["gateway"]["attempts"]] == ["ok"]
