"""Item H and the api findings: every parameter is honoured or refused with a 400 that names it."""

import json

import pytest

from test_gateway import CHAIN, make, metric

OK = [{"role": "user", "content": "hi"}]


def send(c, body, headers=None):
    return c.post("/v1/chat/completions", json=body, headers=headers or {})


@pytest.mark.parametrize("extra,param", [
    ({"max_tokens": -1}, "max_tokens"),  # a negative cost would refill the bucket; -1 is unlimited for Ollama
    ({"max_tokens": 0}, "max_tokens"),
    ({"max_tokens": 8193}, "max_tokens"),
    ({"max_tokens": True}, "max_tokens"),  # bool is an int in Python
    ({"max_tokens": 20.0}, "max_tokens"),
    ({"max_completion_tokens": 0}, "max_completion_tokens"),
    ({"max_tokens": 10, "max_completion_tokens": 20}, "max_completion_tokens"),
    ({"temperature": 2.5}, "temperature"),
    ({"temperature": -0.1}, "temperature"),
    ({"temperature": True}, "temperature"),
    ({"temperature": "hot"}, "temperature"),
    ({"top_p": 1.5}, "top_p"),
    ({"top_k": 0}, "top_k"),
    ({"seed": -1}, "seed"),
    ({"seed": 2**31}, "seed"),
    ({"seed": 1.5}, "seed"),
    ({"stream": True}, "stream"),
    ({"stream": "no"}, "stream"),
    ({"n": 2}, "n"),
    ({"n": 0}, "n"),
    ({"tools": [{"type": "function", "function": {"name": "f"}}]}, "tools"),
    ({"tool_choice": "required"}, "tool_choice"),
    ({"functions": [{"name": "f"}]}, "functions"),
    ({"function_call": {"name": "f"}}, "function_call"),
    ({"logprobs": True}, "logprobs"),
    ({"top_logprobs": 2}, "top_logprobs"),
    ({"logit_bias": {"50256": -100}}, "logit_bias"),
    ({"presence_penalty": 0.5}, "presence_penalty"),
    ({"frequency_penalty": -1}, "frequency_penalty"),
    ({"modalities": ["text", "audio"]}, "modalities"),
    ({"audio": {"voice": "x"}}, "audio"),
    ({"prediction": {"type": "content", "content": "x"}}, "prediction"),
    ({"reasoning_effort": "max"}, "reasoning_effort"),
    ({"think": "yes"}, "think"),
    ({"stop": ""}, "stop"),  # an empty stop string ends the answer at the first token
    ({"stop": ["", "END"]}, "stop"),
    ({"stop": ["a", "b", "c", "d", "e"]}, "stop"),
    ({"stop": 3}, "stop"),
    ({"response_format": {"type": "xml"}}, "response_format"),
    ({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}}, "response_format"),
    ({"response_format": "json"}, "response_format"),
    ({"model": ["big"]}, "model"),
    ({"model": {"a": 1}}, "model"),
    ({"model": 123}, "model"),
    ({"model": False}, "model"),
    ({"model": ""}, "model"),
    ({"model": "\ud800"}, "model"),
    ({"model": "bad name"}, "model"),
    ({"messages": []}, "messages"),
    ({"messages": "hi"}, "messages"),
    ({"messages": ["hi"]}, "messages"),
    ({"messages": [{"role": "tool", "content": "x"}]}, "messages"),
    ({"messages": [{"role": "robot", "content": "x"}]}, "messages"),
    ({"messages": [{"role": "user", "content": None}]}, "messages"),
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]}, "messages"),
    ({"messages": [{"role": "user", "content": "x", "images": ["aGk="]}]}, "messages"),
    ({"messages": [{"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]}]}, "messages"),
])
def test_bad_parameters_are_400_with_the_param_named(r, clock, fake, tmp_path, extra, param):
    c, m, log = make(r, clock, fake, tmp_path)
    res = send(c, {"messages": OK, **extra})
    assert res.status_code == 400, res.get_json()
    err = res.get_json()["error"]
    assert err["param"] == param and err["type"] == "invalid_request_error"
    assert fake.calls == []


@pytest.mark.parametrize("raw,param", [
    ('{"messages": [{"role": "user", "content": "hi"}], "temperature": NaN}', "temperature"),
    ('{"messages": [{"role": "user", "content": "hi"}], "top_p": Infinity}', "top_p"),
    ('{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1e400}', "max_tokens"),
    ('{"messages": [{"role": "user", "content": "hi"}], "seed": 1e400}', "seed"),
    ('{"messages": [{"role": "user", "content": "hi"}], "response_format": {"type": "json_schema", '
     '"json_schema": {"schema": {"type": "number", "maximum": NaN}}}}', "response_format"),
])
def test_nan_infinity_and_overflow_are_400_and_never_reach_the_breaker(r, clock, fake, tmp_path, raw, param):
    c, m, _ = make(r, clock, fake, tmp_path, breaker_failures=1)
    for _ in range(3):
        res = c.post("/v1/chat/completions", data=raw, content_type="application/json")
        assert res.status_code == 400 and res.get_json()["error"]["param"] == param
    assert r.keys("t:breaker:*") == [] and fake.calls == []


def test_a_body_that_is_not_json_is_400(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path)
    res = c.post("/v1/chat/completions", data="{nope", content_type="application/json")
    assert res.status_code == 400 and res.get_json()["error"]["code"] == "invalid_json"


@pytest.mark.parametrize("depth", [65, 5_000, 50_000])
def test_a_deeply_nested_body_is_400_not_a_crash(r, clock, fake, tmp_path, depth):
    # json.loads accepts thousands of levels (5,000 is a 10 KB body); the old recursive walk then raised
    # RecursionError, which became a 500 with no call log line.
    c, m, log = make(r, clock, fake, tmp_path)
    raw = '{"messages": [{"role": "user", "content": "hi"}], "junk": ' + "[" * depth + "]" * depth + "}"
    res = c.post("/v1/chat/completions", data=raw, content_type="application/json")
    assert res.status_code == 400 and res.get_json()["error"]["code"] == "invalid_json"
    assert "nested" in res.get_json()["error"]["message"] or depth > 100_000
    assert json.loads(log.read_text())["outcome"] == "invalid_request" and fake.calls == []


def test_nesting_up_to_the_limit_is_accepted(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path)
    raw = '{"messages": [{"role": "user", "content": "hi"}], "metadata": ' + "[" * 63 + "]" * 63 + "}"
    assert c.post("/v1/chat/completions", data=raw, content_type="application/json").status_code == 200


@pytest.mark.parametrize("value", ["soon", "-5", "0", "1.5", "99999999999"])
def test_a_bad_deadline_header_is_400(r, clock, fake, tmp_path, value):
    c, m, _ = make(r, clock, fake, tmp_path)
    res = send(c, {"messages": OK}, {"X-Deadline-Ms": value})
    assert res.status_code == 400 and res.get_json()["error"]["param"] == "X-Deadline-Ms"


def test_a_refused_request_is_counted_and_logged(r, clock, fake, tmp_path):
    c, m, log = make(r, clock, fake, tmp_path)
    send(c, {"model": "big", "messages": OK, "n": 3}, {"X-Experiment": "run-1"})
    assert metric(m, "gatewise_requests_total", {"served_model": "none", "outcome": "invalid_request"}) == 1
    rec = json.loads(log.read_text())
    assert (rec["status"], rec["outcome"], rec["param"], rec["requested"], rec["experiment"]) == \
        (400, "invalid_request", "n", "big", "run-1")
    assert len(rec["messages_sha256"]) == 64
    assert r.keys("*") == []  # no bucket was touched


def test_harmless_and_unknown_fields_are_ignored(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path)
    res = send(c, {"messages": OK, "user": "u1", "metadata": {"a": "b"}, "store": False, "service_tier": "auto",
                   "parallel_tool_calls": True, "stream_options": {"include_usage": True}, "stream": False,
                   "n": 1, "tools": [], "tool_choice": "none", "logprobs": False, "presence_penalty": 0,
                   "logit_bias": {}, "modalities": ["text"], "something_new": 1, "stop": []})
    assert res.status_code == 200


def test_text_parts_are_joined_and_extra_message_keys_never_reach_ollama(r, clock, fake, tmp_path):
    c, m, log = make(r, clock, fake, tmp_path)
    parts = [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]
    send(c, {"messages": [{"role": "user", "content": parts, "name": "ann", "thinking": "hmm"}]})
    send(c, {"messages": [{"role": "user", "content": "hello\nworld"}]})
    assert fake.calls[0]["messages"] == [{"role": "user", "content": "hello\nworld"}]
    a, b = (json.loads(x)["messages_sha256"] for x in log.read_text().splitlines())
    assert a == b  # the same prompt hashes the same however it was sent


def test_a_developer_message_reaches_ollama_as_system(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path)
    send(c, {"messages": [{"role": "developer", "content": "Answer in JSON"}, *OK]})
    assert fake.calls[0]["messages"][0] == {"role": "system", "content": "Answer in JSON"}


def test_openai_parameters_are_mapped_to_ollama(r, clock, fake, tmp_path):
    c, m, log = make(r, clock, fake, tmp_path)
    schema = {"type": "object", "properties": {"a": {"type": "number"}}}
    send(c, {"messages": OK, "max_completion_tokens": 33, "temperature": 0.5, "top_p": 0.9, "top_k": 20,
             "seed": 4, "stop": "END", "response_format": {"type": "json_schema", "json_schema": {"schema": schema}}})
    p = fake.calls[0]["params"]
    assert (p.max_tokens, p.temperature, p.top_p, p.top_k, p.seed, p.stop, p.format) == \
        (33, 0.5, 0.9, 20, 4, ("END",), schema)
    send(c, {"messages": OK, "response_format": {"type": "json_object"}, "stop": ["a", "b"]})
    assert fake.calls[1]["params"].format == "json" and fake.calls[1]["params"].stop == ("a", "b")
    send(c, {"messages": OK, "response_format": {"type": "text"}})
    assert fake.calls[2]["params"].format is None
    params = json.loads(log.read_text().splitlines()[0])["params"]
    assert params["format"] == "schema" and params["top_k"] == 20 and params["stop"] == ["END"]


@pytest.mark.parametrize("body,think", [
    ({}, None),
    ({"reasoning_effort": "none"}, False),
    ({"reasoning_effort": "minimal"}, False),
    ({"reasoning_effort": "high"}, True),
    ({"reasoning_effort": "none", "think": True}, True),  # an explicit think wins
])
def test_reasoning_effort_maps_to_think(r, clock, fake, tmp_path, body, think):
    c, m, _ = make(r, clock, fake, tmp_path)
    send(c, {"messages": OK, **body})
    assert fake.calls[0]["think"] is think


def test_the_default_think_setting_applies_only_when_the_client_is_silent(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, default_think=False)
    send(c, {"messages": OK})
    send(c, {"messages": OK, "think": True})
    send(c, {"messages": OK, "reasoning_effort": "low"})
    assert [x["think"] for x in fake.calls] == [False, True, True]


def test_a_body_over_the_limit_is_a_json_413_and_never_reaches_a_model(r, clock, fake, tmp_path):
    c, m, log = make(r, clock, fake, tmp_path, max_body_bytes=2000)
    res = send(c, {"messages": [{"role": "user", "content": "x" * 5000}]}, {"X-Experiment": "run-1"})
    assert res.status_code == 413 and res.get_json()["error"]["code"] == "request_too_large"
    assert "2000 bytes" in res.get_json()["error"]["message"]
    assert fake.calls == []
    # API-6: logged and counted like every other refusal, so the request is not missing from the record.
    rec = json.loads(log.read_text())
    assert (rec["status"], rec["outcome"], rec["experiment"]) == (413, "body_too_large", "run-1")
    assert metric(m, "gatewise_requests_total", {"served_model": "none", "outcome": "body_too_large"}) == 1


def test_unknown_routes_and_methods_answer_json(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path)
    res = c.get("/v1/chat/completions")
    assert res.status_code == 405 and res.is_json and res.get_json()["error"]["code"] == "method_not_allowed"
    res = c.post("/v1/completions", json={})
    assert res.status_code == 404 and res.is_json


def test_the_max_tokens_cap_is_a_setting(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, max_tokens_cap=100, default_max_tokens=50)
    assert send(c, {"messages": OK, "max_tokens": 101}).status_code == 400
    assert send(c, {"messages": OK, "max_tokens": 100}).status_code == 200
    send(c, {"messages": OK})
    assert fake.calls[-1]["max_tokens"] == 50
    assert CHAIN[0] == fake.calls[-1]["model"]
