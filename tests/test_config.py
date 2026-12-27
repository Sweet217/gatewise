"""from_env reads every GATEWISE_* setting and refuses bad values at startup (OPS-13, RL-12, RL-15)."""

import json

import pytest

from gateway.app import thread_warning
from gateway.config import Bucket, Config, ConfigError, from_env

EVERYTHING = {
    "GATEWISE_OLLAMA_URL": "http://ollama:11434",
    "GATEWISE_REDIS_URL": "redis://r:6379/1",
    "GATEWISE_REDIS_TIMEOUT_S": "0.25",
    "GATEWISE_CHAIN": "a, b",
    "GATEWISE_MODEL_BUCKETS": json.dumps({"a": [4000, 50]}),
    "GATEWISE_CLIENT_BUCKET": "30,2",
    "GATEWISE_TIMEOUTS": json.dumps({"a": 90}),
    "GATEWISE_DEFAULT_TIMEOUT_S": "60",
    "GATEWISE_BREAKER_FAILURES": "5",
    "GATEWISE_BREAKER_WINDOW_S": "30",
    "GATEWISE_BREAKER_COOLDOWN_S": "10",
    "GATEWISE_DEFAULT_MAX_TOKENS": "256",
    "GATEWISE_MAX_TOKENS_CAP": "1024",
    "GATEWISE_NUM_CTX": json.dumps({"b": 8192}),
    "GATEWISE_DEFAULT_NUM_CTX": "2048",
    "GATEWISE_GUARD_CHARS_PER_TOKEN": "2.5",
    "GATEWISE_DEFAULT_THINK": "False",
    "GATEWISE_MAX_INFLIGHT": json.dumps({"a": 2}),
    "GATEWISE_DEFAULT_MAX_INFLIGHT": "3",
    "GATEWISE_EXCLUSIVE": json.dumps([["a", "b"]]),
    "GATEWISE_MAX_BODY_BYTES": "4096",
    "GATEWISE_THREADS": "16",
    "GATEWISE_CALL_LOG": "/tmp/x.jsonl",
    "GATEWISE_KEY_PREFIX": "exp1",
    "GATEWISE_SHARED_PREFIX": "ollama-a",
}


def test_every_setting_is_read(monkeypatch):
    for k, v in EVERYTHING.items():
        monkeypatch.setenv(k, v)
    c = from_env()
    assert (c.ollama_url, c.redis_url, c.redis_timeout_s) == ("http://ollama:11434", "redis://r:6379/1", 0.25)
    assert c.chain == ("a", "b")
    assert c.model_buckets == {"a": Bucket(4000, 50)} and c.client_bucket == Bucket(30, 2)
    assert (c.timeouts_s, c.default_timeout_s) == ({"a": 90.0}, 60.0)
    assert (c.breaker_failures, c.breaker_window_s, c.breaker_cooldown_s) == (5, 30.0, 10.0)
    assert (c.default_max_tokens, c.max_tokens_cap) == (256, 1024)
    assert (c.num_ctx, c.default_num_ctx, c.guard_chars_per_token) == ({"b": 8192}, 2048, 2.5)
    assert c.default_think is False
    assert (c.max_inflight, c.default_max_inflight, c.exclusive) == ({"a": 2}, 3, (("a", "b"),))
    assert (c.max_body_bytes, c.threads, c.call_log_path, c.key_prefix) == (4096, 16, "/tmp/x.jsonl", "exp1")
    assert c.shared_prefix == "ollama-a"
    assert c.group_of("a") == ("b",) and c.group_of("c") == ()


def test_the_defaults(monkeypatch):
    for k in EVERYTHING:
        monkeypatch.delenv(k, raising=False)
    c = from_env()
    assert c == Config()
    assert (c.threads, c.default_max_inflight, c.default_think, c.key_prefix) == (32, 4, None, "gatewise")
    assert c.shared_prefix == "gatewise"


def test_an_experiment_prefix_still_shares_the_ollama_state(monkeypatch):
    # RD-4: a second gateway with its own GATEWISE_KEY_PREFIX gets its own buckets and breakers, but the same
    # leases and timings, because both fill the same Ollama queue.
    monkeypatch.setenv("GATEWISE_KEY_PREFIX", "exp1")
    monkeypatch.delenv("GATEWISE_SHARED_PREFIX", raising=False)
    c = from_env()
    assert (c.key_prefix, c.shared_prefix) == ("exp1", "gatewise")


@pytest.mark.parametrize("raw,think", [("", None), ("true", True), ("TRUE", True), ("false", False)])
def test_default_think_is_read_case_insensitively(monkeypatch, raw, think):
    monkeypatch.setenv("GATEWISE_DEFAULT_THINK", raw)
    assert from_env().default_think is think


@pytest.mark.parametrize("name,value", [
    ("GATEWISE_DEFAULT_THINK", "1"),
    ("GATEWISE_MODEL_BUCKETS", json.dumps({"a": [4000, 0]})),  # refill 0 would make an empty bucket a 413
    ("GATEWISE_MODEL_BUCKETS", "{oops"),
    ("GATEWISE_CLIENT_BUCKET", "0,1"),
    ("GATEWISE_CLIENT_BUCKET", "lots"),
    ("GATEWISE_BREAKER_FAILURES", "0"),
    ("GATEWISE_BREAKER_COOLDOWN_S", "-1"),
    ("GATEWISE_MAX_INFLIGHT", json.dumps({"a": 0})),
    ("GATEWISE_EXCLUSIVE", json.dumps(["a", "b"])),
    ("GATEWISE_THREADS", "many"),
    ("GATEWISE_CHAIN", ""),
    ("GATEWISE_KEY_PREFIX", ""),
    ("GATEWISE_SHARED_PREFIX", ""),
    ("GATEWISE_MAX_TOKENS_CAP", "100"),  # below the default max_tokens of 512
])
def test_bad_settings_stop_the_gateway_at_startup(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ConfigError):
        from_env()


def test_a_warning_when_threads_are_fewer_than_the_in_flight_slots():
    assert thread_warning(Config()) is None  # 32 threads, 3 x 4 slots
    warning = thread_warning(Config(threads=16))
    assert warning and "at least 20" in warning
