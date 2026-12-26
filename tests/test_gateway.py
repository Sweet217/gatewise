import json

import pytest

from gateway.app import create_app
from gateway.bucket import Buckets
from gateway.config import Bucket, Config
from gateway.metrics import Metrics

CHAIN = ("big", "mid", "small")
MSGS = [{"role": "user", "content": "x" * 40}]  # about 10 tokens; with max_tokens=20 a call costs 30


def make(r, clock, fake, tmp_path, **cfg):
    defaults = dict(chain=CHAIN, call_log_path=str(tmp_path / "calls.jsonl"), key_prefix="t",
                    client_bucket=Bucket(capacity=100, refill_per_s=100))
    defaults.update(cfg)
    m = Metrics()
    app = create_app(Config(**defaults), r=r, upstream=fake, metrics=m, clock_ms=clock)
    return app.test_client(), m, tmp_path / "calls.jsonl"


def post(client, model="auto", headers=None, **extra):
    body = {"model": model, "messages": MSGS, "max_tokens": 20, **extra}
    return client.post("/v1/chat/completions", json=body, headers=headers or {})


def metric(m, name, labels):
    return m.registry.get_sample_value(name, labels) or 0


def test_auto_is_served_by_the_first_model_in_the_chain(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c).get_json()
    assert res["model"] == "big"
    assert res["choices"][0]["message"]["content"] == "answer from big"
    assert res["gateway"]["fallback"] is False
    assert res["usage"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def test_an_empty_bucket_falls_back_to_the_next_model(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, model_buckets={"big": Bucket(capacity=50, refill_per_s=0.001)})
    assert post(c).get_json()["model"] == "big"  # charged 30, real use 15, so 15 back: 35 left
    assert post(c).get_json()["model"] == "big"  # 20 left, less than the 30 a call needs
    res = post(c).get_json()
    assert res["model"] == "mid"
    assert [a["outcome"] for a in res["gateway"]["attempts"]] == ["rate_limited", "ok"]
    assert metric(m, "gatewise_fallbacks_total", {"from_model": "big", "to_model": "mid", "reason": "rate_limited"}) == 1


def test_an_error_falls_back_and_the_failed_model_gets_its_tokens_back(r, clock, fake, tmp_path):
    fake.behaviour = {"big": "error"}
    c, m, _ = make(r, clock, fake, tmp_path, model_buckets={"big": Bucket(capacity=30, refill_per_s=0.001)})
    res = post(c).get_json()
    assert res["model"] == "mid"
    assert res["gateway"]["attempts"][0]["outcome"] == "error"
    fake.behaviour = {}
    assert post(c).get_json()["model"] == "big"  # the refund left room for one more call


def test_repeated_errors_open_the_breaker_and_the_model_is_skipped(r, clock, fake, tmp_path):
    fake.behaviour = {"big": "error"}
    c, m, _ = make(r, clock, fake, tmp_path, breaker_failures=2)
    post(c)
    post(c)
    calls_before = len(fake.calls)
    res = post(c).get_json()
    assert res["gateway"]["attempts"][0]["outcome"] == "circuit_open"
    assert [x["model"] for x in fake.calls[calls_before:]] == ["mid"]  # big was not called at all
    assert metric(m, "gatewise_breaker_opened_total", {"model": "big"}) == 1


def test_a_named_model_in_the_chain_only_falls_back_below_it(r, clock, fake, tmp_path):
    fake.behaviour = {"mid": "error", "small": "error"}
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c, model="mid")
    assert res.status_code == 502
    assert [a["model"] for a in res.get_json()["gateway"]["attempts"]] == ["mid", "small"]


def test_a_model_outside_the_chain_never_falls_back(r, clock, fake, tmp_path):
    fake.behaviour = {"other": "error"}
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c, model="other")
    assert res.status_code == 502
    assert [x["model"] for x in fake.calls] == ["other"]


def test_when_every_bucket_is_empty_the_answer_is_429_with_retry_after(r, clock, fake, tmp_path):
    spec = Bucket(capacity=30, refill_per_s=10)
    c, m, log = make(r, clock, fake, tmp_path, model_buckets={k: spec for k in CHAIN})
    drain = Buckets(r, "t", clock)
    for k in CHAIN:
        drain.take(f"model:{k}", spec, 30)
    res = post(c)
    assert res.status_code == 429
    assert res.headers["Retry-After"] == "3"  # 30 tokens at 10 a second
    assert fake.calls == []


def test_a_call_bigger_than_every_bucket_is_413_not_a_retry(r, clock, fake, tmp_path):
    tiny = Bucket(capacity=5, refill_per_s=10)
    c, m, log = make(r, clock, fake, tmp_path, model_buckets={k: tiny for k in CHAIN})
    res = post(c)
    assert res.status_code == 413 and "Retry-After" not in res.headers
    assert fake.calls == []


def test_a_timeout_on_every_model_is_504(r, clock, fake, tmp_path):
    fake.behaviour = {k: "timeout" for k in CHAIN}
    c, m, _ = make(r, clock, fake, tmp_path)
    assert post(c).status_code == 504


def test_the_deadline_header_caps_each_attempt(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, default_timeout_s=120)
    post(c, headers={"X-Deadline-Ms": "3000"})
    assert fake.calls[0]["timeout_s"] <= 3.0


def test_the_client_bucket_answers_429_and_never_reaches_a_model(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, client_bucket=Bucket(capacity=1, refill_per_s=0.001))
    assert post(c, headers={"X-Client-Id": "a"}).status_code == 200
    assert post(c, headers={"X-Client-Id": "a"}).status_code == 429
    assert post(c, headers={"X-Client-Id": "b"}).status_code == 200
    assert len(fake.calls) == 2
    assert metric(m, "gatewise_client_rejected_total", {}) == 1


def test_seed_think_max_tokens_and_context_size_reach_the_model(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, num_ctx={"big": 2048})
    post(c, seed=7, think=False)
    assert fake.calls[0] == {"model": "big", "max_tokens": 20, "seed": 7, "think": False, "timeout_s": 120.0,
                             "num_ctx": 2048}
    fake.behaviour = {"big": "error"}
    post(c)
    assert fake.calls[-1]["model"] == "mid" and fake.calls[-1]["num_ctx"] == 4096  # the default


@pytest.mark.parametrize("body,needle", [
    ({"messages": []}, "messages"),
    ({"messages": [{"role": "user", "content": "x"}], "stream": True}, "streaming"),
    ({"messages": [{"role": "user", "content": "x"}], "think": "yes"}, "think"),
    ({"messages": [{"role": "user", "content": "x"}], "max_tokens": "many"}, "numbers"),
])
def test_bad_requests_are_400(r, clock, fake, tmp_path, body, needle):
    c, m, _ = make(r, clock, fake, tmp_path)
    res = c.post("/v1/chat/completions", json=body)
    assert res.status_code == 400 and needle in res.get_json()["error"]["message"]


def test_every_request_writes_one_call_log_line_with_the_experiment_headers(r, clock, fake, tmp_path):
    fake.behaviour = {"big": "error"}
    c, m, log = make(r, clock, fake, tmp_path)
    post(c, headers={"X-Prompt-Id": "triage", "X-Prompt-Version": "3", "X-Experiment": "run-1"})
    (line,) = log.read_text().splitlines()
    rec = json.loads(line)
    assert rec["served"] == "mid" and rec["outcome"] == "fallback"
    assert (rec["prompt_id"], rec["prompt_version"], rec["experiment"]) == ("triage", "3", "run-1")
    assert [a["outcome"] for a in rec["attempts"]] == ["error", "ok"]
    assert "messages" not in rec and len(rec["messages_sha256"]) == 64


def test_metrics_endpoint_exposes_the_counters(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path)
    post(c)
    text = c.get("/metrics").get_data(as_text=True)
    assert 'gatewise_requests_total{outcome="ok",served_model="big"} 1.0' in text
    assert "gatewise_upstream_seconds_bucket" in text


def test_expected_series_exist_at_zero_before_anything_happens(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path)
    text = c.get("/metrics").get_data(as_text=True)
    assert 'gatewise_breaker_opened_total{model="small"} 0.0' in text
    assert 'gatewise_fallbacks_total{from_model="big",reason="timeout",to_model="mid"} 0.0' in text
    assert 'gatewise_requests_total{outcome="capacity",served_model="none"} 0.0' in text
