"""The status rules for mixed attempt outcomes (RL-13, R9, api-11, OPS-2): one row per mix."""

import pytest

from gateway.router import Attempt
from gateway.status import classify


def A(outcome, wait=0, model="m", **kw):
    return Attempt(model, outcome, retry_after_ms=wait, **kw)


@pytest.mark.parametrize("attempts,outside,status,outcome,retry_after", [
    ([A("ok"), A("bad_request")], False, 400, "bad_request", None),
    ([A("rate_limited", 2000), A("deadline")], False, 504, "deadline", None),
    ([A("timeout"), A("busy", 3000)], False, 504, "timeout", None),
    ([A("error"), A("rate_limited", 2000)], False, 502, "upstream_error", None),
    ([A("error"), A("timeout")], False, 504, "timeout", None),
    ([A("not_found")], True, 404, "model_not_found", None),
    ([A("too_long"), A("too_long"), A("busy", 2500)], False, 429, "capacity", "3"),
    ([A("too_long"), A("rate_limited", -1), A("rate_limited", 1200)], False, 429, "capacity", "2"),
    ([A("not_found"), A("busy", 7000), A("circuit_open", 4000)], False, 429, "capacity", "4"),
    ([A("busy", 0)], False, 429, "capacity", "1"),  # never less than 1 s
    ([A("cold", 15000), A("rate_limited", 9000)], False, 429, "capacity", "9"),
    ([A("circuit_open", 20000), A("circuit_open", 400)], False, 503, "models_unavailable", "1"),
    ([A("too_long"), A("circuit_open", 5000), A("not_found")], False, 503, "models_unavailable", "5"),
    ([A("too_long", prompt_tokens=900, num_ctx=600), A("rate_limited", -1)], False, 400, "context_overflow", None),
    ([A("rate_limited", -1), A("rate_limited", -1), A("not_found")], False, 413, "too_large", None),
    ([A("unsupported"), A("not_found")], False, 400, "bad_request", None),
    ([A("not_found"), A("not_found"), A("not_found")], False, 502, "model_unavailable", None),
    # F1: a model that is idle but too slow for the deadline cannot be helped by waiting, so no 429 for it alone.
    ([A("too_slow"), A("too_slow")], False, 504, "too_slow", None),
    ([A("too_slow"), A("too_long", prompt_tokens=900, num_ctx=600)], False, 504, "too_slow", None),
    ([A("too_slow"), A("busy", 3000)], False, 429, "capacity", "3"),  # the busy one can clear
    ([A("too_slow"), A("cold", 15000)], False, 429, "capacity", "15"),  # the cold one is being warmed
])
def test_each_mix_of_outcomes_has_one_answer(attempts, outside, status, outcome, retry_after):
    v = classify(attempts, outside_chain=outside, max_tokens=100)
    assert (v.status, v.outcome) == (status, outcome)
    assert v.headers.get("Retry-After") == retry_after


def test_a_context_overflow_names_the_biggest_window_and_the_tokens_needed():
    v = classify([A("too_long", prompt_tokens=5000, num_ctx=4096, exact=True),
                  A("too_long", prompt_tokens=4100, num_ctx=8192)], outside_chain=False, max_tokens=512)
    assert v.code == "context_length_exceeded" and v.type == "invalid_request_error" and v.param == "messages"
    assert "maximum context length is 8192 tokens" in v.message and "needs 5512 tokens" in v.message
    assert v.extra["context"]["exact"] is True


def test_a_deadline_tells_openai_clients_not_to_retry():
    assert classify([A("deadline")], outside_chain=False, max_tokens=1).headers["x-should-retry"] == "false"


def test_too_slow_tells_openai_clients_not_to_retry():
    v = classify([A("too_slow")], outside_chain=False, max_tokens=1)
    assert v.headers == {"x-should-retry": "false"} and v.code == "deadline_exceeded"
