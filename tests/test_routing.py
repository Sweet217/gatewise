"""Items A to E and K to N: overflow, thinking, upstream errors, breaker hygiene, charges, models, durations."""

import json

from gateway.config import Bucket
from gateway.upstream import Completion, UpstreamError, UpstreamTimeout
from test_gateway import CHAIN, MSGS, make, metric, post


def outcomes(res):
    return [a["outcome"] for a in res.get_json()["gateway"]["attempts"]]


# A. Overflow ---------------------------------------------------------------------------------------------------------

def test_a_prompt_too_long_for_a_model_skips_it_without_a_charge(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, num_ctx={"big": 60})
    res = post(c)
    assert res.get_json()["model"] == "mid" and outcomes(res) == ["too_long", "ok"]
    assert [x["model"] for x in fake.calls] == ["mid"]
    assert r.keys("t:bucket:model:big") == [] and r.keys("t:breaker:*") == []
    assert metric(m, "gatewise_fallbacks_total", {"from_model": "big", "to_model": "mid", "reason": "too_long"}) == 1


def test_when_no_model_fits_the_answer_is_openai_context_length_exceeded(r, clock, fake, tmp_path):
    c, m, log = make(r, clock, fake, tmp_path, default_num_ctx=60)
    res = post(c)
    body = res.get_json()
    assert res.status_code == 400 and fake.calls == []
    assert body["error"]["code"] == "context_length_exceeded" and body["error"]["param"] == "messages"
    assert "maximum context length is 60 tokens" in body["error"]["message"]
    ctx = body["gateway"]["context"]
    assert ctx["max_tokens"] == 20 and [x["num_ctx"] for x in ctx["models"]] == [60, 60, 60]
    assert ctx["prompt_tokens"] == 14 + 32 + 6  # 40 characters at 3 per token, plus the template allowance
    assert metric(m, "gatewise_requests_total", {"served_model": "none", "outcome": "context_overflow"}) == 1


def test_ollamas_exact_count_falls_back_and_skips_models_that_cannot_fit(r, clock, fake, tmp_path):
    fake.behavior = {"big": "too_long"}  # Ollama counted 5000 prompt tokens
    spec = Bucket(capacity=100, refill_per_s=0.001)
    c, m, _ = make(r, clock, fake, tmp_path, num_ctx={"small": 16384}, model_buckets={"big": spec})
    res = post(c)
    assert res.get_json()["model"] == "small" and outcomes(res) == ["too_long", "too_long", "ok"]
    assert [x["model"] for x in fake.calls] == ["big", "small"]  # mid was skipped on the exact count
    mid = res.get_json()["gateway"]["attempts"][1]
    assert mid["exact"] is True and mid["prompt_tokens"] == 5000
    assert float(r.hget("t:bucket:model:big", "tokens")) == 100  # refunded
    assert r.keys("t:breaker:*") == []


def test_exact_overflow_on_every_model_reports_ollamas_numbers(r, clock, fake, tmp_path):
    fake.behavior = {"big": "too_long"}
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c)
    assert res.status_code == 400
    assert "needs 5020 tokens (5000 in the messages, 20 for the completion)" in res.get_json()["error"]["message"]


def test_a_context_shift_is_flagged_as_length(r, clock, fake, tmp_path):
    fake.completion = {"big": {"prompt_tokens": 4000, "completion_tokens": 200}}
    c, m, log = make(r, clock, fake, tmp_path)
    res = post(c).get_json()
    assert res["choices"][0]["finish_reason"] == "length"
    assert res["gateway"]["attempts"][0]["context_shifted"] is True
    assert json.loads(log.read_text())["finish_reason"] == "length"


def test_the_guard_can_be_turned_off(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, default_num_ctx=60, guard_chars_per_token=0)
    assert post(c).status_code == 200


def test_the_bucket_still_charges_four_characters_per_token(r, clock, fake, tmp_path):
    during = {}

    def look(model, messages, params):
        during["tokens"] = float(r.hget("t:bucket:model:big", "tokens"))
        raise UpstreamTimeout(f"{model}: no answer")

    fake.behavior = {"big": look}
    c, m, _ = make(r, clock, fake, tmp_path, model_buckets={"big": Bucket(capacity=100, refill_per_s=0.001)})
    res = post(c)
    assert during["tokens"] == 70  # 40 // 4 + 20 charged while the call runs
    # E: the timeout gives it back. Ollama stops generating when the gateway gives up, and nothing was delivered.
    assert "charged" not in res.get_json()["gateway"]["attempts"][0]
    assert float(r.hget("t:bucket:model:big", "tokens")) == 100


# B. Thinking ---------------------------------------------------------------------------------------------------------

def test_think_is_dropped_for_a_model_that_cannot_think(r, clock, fake, tmp_path):
    fake.capabilities = {"small": ["completion", "tools"]}
    c, m, log = make(r, clock, fake, tmp_path)
    res = post(c, model="small", think=True).get_json()
    assert fake.calls[0]["think"] is None
    assert res["gateway"]["attempts"][0]["think_dropped"] is True
    assert json.loads(log.read_text())["think_sent"] is None


def test_think_false_on_a_model_that_cannot_think_is_stripped_but_not_counted_as_dropped(r, clock, fake, tmp_path):
    # Found live: think false sent to qwen2.5:1.5b was marked think_dropped, which would overcount drops in analysis.
    fake.capabilities = {"small": ["completion"], "big": ["completion", "thinking"]}
    c, m, log = make(r, clock, fake, tmp_path)
    res = post(c, model="small", think=False).get_json()
    assert fake.calls[0]["think"] is None
    assert "think_dropped" not in res["gateway"]["attempts"][0]
    assert json.loads(log.read_text())["think_sent"] is None
    post(c, model="big", think=False)
    assert fake.calls[1]["think"] is False
    assert json.loads(log.read_text().splitlines()[-1])["think_sent"] is False


def test_capabilities_are_asked_once_and_not_cached_when_ollama_cannot_say(r, clock, fake, tmp_path):
    fake.capabilities = {"big": ["completion", "thinking"]}
    c, m, _ = make(r, clock, fake, tmp_path)
    post(c, think=True)
    post(c, think=True)
    post(c, model="mid", think=True)
    post(c, model="mid", think=True)
    post(c)  # think unset: nothing to check
    assert fake.show_calls == ["big", "mid", "mid"]
    assert [x["think"] for x in fake.calls[:4]] == [True, True, True, True]


def test_a_does_not_support_thinking_400_retries_once_without_think(r, clock, fake, tmp_path):
    fake.behavior = {"small": "no_think"}
    spec = Bucket(capacity=100, refill_per_s=0.001)
    c, m, _ = make(r, clock, fake, tmp_path, model_buckets={"small": spec})
    res = post(c, model="small", think=True)
    assert res.status_code == 200 and outcomes(res) == ["ok"]
    assert [x["think"] for x in fake.calls] == [True, None]
    assert res.get_json()["gateway"]["attempts"][0]["think_dropped"] is True
    assert float(r.hget("t:bucket:model:small", "tokens")) == 85  # charged once: 100 - 30 + 15 back
    post(c, model="small", think=True)
    assert fake.calls[-1]["think"] is None and len(fake.calls) == 3  # remembered: no second refusal
    assert r.keys("t:breaker:*") == []


def test_thinking_comes_back_as_reasoning_content(r, clock, fake, tmp_path):
    fake.completion = {"big": {"thinking": "Let me add 2 and 3.", "content": "5"}}
    c, m, log = make(r, clock, fake, tmp_path, log_bodies=True)
    msg = post(c).get_json()["choices"][0]["message"]
    assert msg == {"role": "assistant", "content": "5", "reasoning_content": "Let me add 2 and 3."}
    assert json.loads(log.read_text())["thinking"] == "Let me add 2 and 3."
    fake.completion = {}
    assert "reasoning_content" not in post(c).get_json()["choices"][0]["message"]


# N. finish_reason ----------------------------------------------------------------------------------------------------

def test_an_empty_answer_after_thinking_is_length(r, clock, fake, tmp_path):
    fake.completion = {"big": {"thinking": "Hmm, " * 50, "content": "", "completion_tokens": 20,
                               "done_reason": "stop"}}
    c, m, _ = make(r, clock, fake, tmp_path)
    assert post(c).get_json()["choices"][0]["finish_reason"] == "length"


def test_done_reason_length_is_length(r, clock, fake, tmp_path):
    fake.completion = {"big": {"done_reason": "length"}}
    c, m, _ = make(r, clock, fake, tmp_path)
    assert post(c).get_json()["choices"][0]["finish_reason"] == "length"


# C. Upstream 4xx -----------------------------------------------------------------------------------------------------

def test_an_ollama_400_about_the_request_is_a_400_and_ends_the_chain(r, clock, fake, tmp_path):
    fake.behavior = {"big": "bad_request"}
    spec = Bucket(capacity=100, refill_per_s=0.001)
    c, m, _ = make(r, clock, fake, tmp_path, model_buckets={"big": spec})
    res = post(c)
    assert res.status_code == 400 and "invalid option" in res.get_json()["error"]["message"]
    assert [x["model"] for x in fake.calls] == ["big"]
    assert float(r.hget("t:bucket:model:big", "tokens")) == 100 and r.keys("t:breaker:*") == []
    assert metric(m, "gatewise_requests_total", {"served_model": "none", "outcome": "bad_request"}) == 1


def test_a_chain_model_that_is_not_pulled_falls_back_without_blame(r, clock, fake, tmp_path):
    fake.behavior = {"big": "not_found"}
    spec = Bucket(capacity=100, refill_per_s=0.001)
    c, m, _ = make(r, clock, fake, tmp_path, breaker_failures=1, model_buckets={"big": spec})
    res = post(c)
    assert res.get_json()["model"] == "mid" and outcomes(res) == ["not_found", "ok"]
    assert r.keys("t:breaker:*") == []
    # C: a 404 refunds, or a chain model that is not pulled would drain its own bucket on every request.
    assert float(r.hget("t:bucket:model:big", "tokens")) == 100


def test_when_no_chain_model_is_pulled_the_answer_is_502_model_unavailable(r, clock, fake, tmp_path):
    fake.behavior = {k: "not_found" for k in CHAIN}
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c)
    assert res.status_code == 502 and res.get_json()["error"]["code"] == "model_unavailable"


def test_unsupported_and_ollama_busy_fall_back_without_blame(r, clock, fake, tmp_path):
    fake.behavior = {"big": "unsupported", "mid": "busy"}
    c, m, _ = make(r, clock, fake, tmp_path, breaker_failures=1)
    res = post(c)
    assert res.get_json()["model"] == "small" and outcomes(res) == ["unsupported", "busy", "ok"]
    assert r.keys("t:breaker:*") == []


def test_a_5xx_counts_toward_the_breaker(r, clock, fake, tmp_path):
    fake.behavior = {"big": "error"}
    c, m, _ = make(r, clock, fake, tmp_path, breaker_failures=1)
    post(c)
    assert r.exists("t:breaker:open:big")


def test_an_unexpected_exception_refunds_the_charge_and_releases_the_lease(r, clock, fake, tmp_path):
    def boom(model, messages, params):
        raise KeyError("parsing bug")

    fake.behavior = {"big": boom}
    c, m, log = make(r, clock, fake, tmp_path, model_buckets={"big": Bucket(capacity=100, refill_per_s=0.001)})
    res = post(c, headers={"X-Experiment": "run-1"})
    assert res.status_code == 500 and res.get_json()["error"]["type"] == "internal_error"
    assert float(r.hget("t:bucket:model:big", "tokens")) == 100
    assert r.zcard("t:inflight:big") == 0
    assert metric(m, "gatewise_requests_total", {"served_model": "none", "outcome": "internal_error"}) == 1
    # API-6: a crash still writes its call log line.
    (line,) = log.read_text().splitlines()
    rec = json.loads(line)
    assert (rec["status"], rec["outcome"], rec["error"], rec["experiment"]) == (500, "internal_error", "KeyError",
                                                                                "run-1")


# Models outside the chain (C, K, RL-10) ------------------------------------------------------------------------------

def test_a_model_outside_the_chain_that_is_not_pulled_is_404_and_creates_nothing(r, clock, fake, tmp_path):
    c, m, log = make(r, clock, fake, tmp_path)
    before = c.get("/metrics").get_data(as_text=True).count("\n")
    for i in range(50):
        res = post(c, model=f"junk-{i}")
        assert res.status_code == 404 and res.get_json()["error"]["code"] == "model_not_found"
    after = c.get("/metrics").get_data(as_text=True)
    assert after.count("\n") == before and "junk" not in after
    assert r.keys("*") == [] and fake.calls == []
    assert fake.tags_calls == 1  # junk names do not each ask Ollama again


def test_a_name_without_a_tag_matches_latest(r, clock, fake, tmp_path):
    fake.tags_list = ["llama3:latest"]
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c, model="llama3")
    assert res.status_code == 200 and fake.calls[0]["model"] == "llama3:latest"
    assert metric(m, "gatewise_requests_total", {"served_model": "other", "outcome": "ok"}) == 1


def test_when_ollama_cannot_list_models_only_chain_models_are_served(r, clock, fake, tmp_path):
    fake.tags_list = None
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c, model="other")
    assert res.status_code == 502 and res.get_json()["error"]["code"] == "upstream_unreachable"
    assert post(c).status_code == 200


def test_a_listed_model_that_vanished_is_404(r, clock, fake, tmp_path):
    fake.behavior = {"other": "not_found"}
    c, m, _ = make(r, clock, fake, tmp_path, model_buckets={"other": Bucket(capacity=100, refill_per_s=0.001)})
    res = post(c, model="other")
    assert res.status_code == 404 and res.get_json()["error"]["code"] == "model_not_found"
    assert float(r.hget("t:bucket:model:other", "tokens")) == 100  # refunded


def test_v1_models_lists_the_chain_then_the_other_pulled_models(r, clock, fake, tmp_path):
    fake.tags_list = ["mid", "extra:7b"]
    c, m, _ = make(r, clock, fake, tmp_path)
    body = c.get("/v1/models").get_json()
    assert body["object"] == "list"
    assert [x["id"] for x in body["data"]] == ["big", "mid", "small", "extra:7b"]
    assert body["data"][0]["object"] == "model"
    fake.tags_list = None
    c2, _, _ = make(r, clock, fake, tmp_path)
    assert [x["id"] for x in c2.get("/v1/models").get_json()["data"]] == list(CHAIN)


# D and E. Breaker hygiene and charges on timeout ---------------------------------------------------------------------

def test_a_timeout_caused_by_the_clients_deadline_never_counts(r, clock, fake, tmp_path):
    fake.behavior = {k: "timeout" for k in CHAIN}
    c, m, _ = make(r, clock, fake, tmp_path, breaker_failures=1)
    res = post(c, headers={"X-Deadline-Ms": "5000"})
    assert res.status_code == 504 and outcomes(res) == ["deadline"]
    assert res.headers["x-should-retry"] == "false"
    assert r.keys("t:breaker:*") == []


def test_a_timeout_behind_other_calls_does_not_count(r, clock, fake, tmp_path):
    fake.behavior = {"big": "timeout"}
    r.zadd("t:inflight:big", {"someone-else": clock() + 600_000})
    c, m, _ = make(r, clock, fake, tmp_path, breaker_failures=1)
    res = post(c)
    first = res.get_json()["gateway"]["attempts"][0]
    assert first["outcome"] == "timeout" and "queued behind 1" in first["detail"] and first["inflight"] == 1
    assert r.keys("t:breaker:*") == []


def test_a_timeout_on_a_model_that_was_not_loaded_does_not_count(r, clock, fake, tmp_path):
    fake.behavior = {"big": "timeout"}
    fake.loaded = ["mid"]
    c, m, _ = make(r, clock, fake, tmp_path, breaker_failures=1)
    res = post(c)
    first = res.get_json()["gateway"]["attempts"][0]
    assert "cold load" in first["detail"] and first["resident"] is False
    assert r.keys("t:breaker:*") == []
    # F3: the aborted load is started again in the background, so the next request finds the model loaded.
    assert fake.warmed == [("big", 4096)]


def test_a_timeout_at_the_models_own_limit_counts_even_with_a_deadline(r, clock, fake, tmp_path):
    # D: only a timeout caused by the deadline is "deadline". Here the model's own 10 s timeout binds, well inside
    # the 200 s deadline, so the model is to blame.
    fake.behavior = {"big": "timeout"}
    fake.loaded = ["big", "mid", "small"]
    c, m, _ = make(r, clock, fake, tmp_path, breaker_failures=1, timeouts_s={"big": 10})
    res = post(c, headers={"X-Deadline-Ms": "200000"})
    assert outcomes(res) == ["timeout", "ok"] and fake.calls[0]["timeout_s"] == 10
    assert r.exists("t:breaker:open:big")


def test_short_deadlines_do_not_drain_the_bucket(r, clock, fake, tmp_path):
    # F5: four requests give up after 1 s, and Ollama stops each generation. Keeping each 4,010-token charge left
    # the default 20,000-token bucket at 3,960, so every client was sent past big for about 40 s.
    fake.behavior = {"big": "timeout"}
    c, m, _ = make(r, clock, fake, tmp_path)
    for _ in range(4):
        res = post(c, max_tokens=4000, headers={"X-Deadline-Ms": "1000"})
        assert res.status_code == 504 and outcomes(res) == ["deadline"]
    assert float(r.hget("t:bucket:model:big", "tokens")) == 20_000
    fake.behavior = {}
    assert outcomes(post(c, max_tokens=4000)) == ["ok"]


def test_a_timeout_on_an_idle_loaded_model_counts(r, clock, fake, tmp_path):
    fake.behavior = {"big": "timeout"}
    fake.loaded = ["big"]
    c, m, _ = make(r, clock, fake, tmp_path, breaker_failures=1)
    post(c)
    assert r.exists("t:breaker:open:big")
    assert metric(m, "gatewise_upstream_seconds_count", {"model": "big", "outcome": "timeout"}) == 1


def test_when_every_breaker_is_open_the_answer_is_503_with_the_cooldown(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, breaker_cooldown_s=600)
    for k in CHAIN:
        r.set(f"t:breaker:open:{k}", 1, px=400_000 if k == "mid" else 590_000)
    res = post(c)
    assert res.status_code == 503 and res.get_json()["error"]["code"] == "models_unavailable"
    assert 399 <= int(res.headers["Retry-After"]) <= 400
    assert metric(m, "gatewise_requests_total", {"served_model": "none", "outcome": "models_unavailable"}) == 1


# Debt (G) and the bucket gauge ---------------------------------------------------------------------------------------

def test_a_real_count_above_the_estimate_puts_the_bucket_in_debt(r, clock, fake, tmp_path):
    fake.completion = {"big": {"prompt_tokens": 120, "completion_tokens": 20}}
    c, m, _ = make(r, clock, fake, tmp_path, model_buckets={"big": Bucket(capacity=100, refill_per_s=0.001)})
    res = post(c).get_json()
    assert res["gateway"]["attempts"][0]["charged"] == 140
    assert float(r.hget("t:bucket:model:big", "tokens")) == -40
    assert metric(m, "gatewise_bucket_tokens", {"model": "big"}) == -40
    assert post(c).get_json()["model"] == "mid"  # nothing waits: big is skipped until its debt is repaid


def test_the_bucket_gauge_shows_the_level_after_the_refund(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, model_buckets={"big": Bucket(capacity=100, refill_per_s=0.001)})
    post(c)
    assert metric(m, "gatewise_bucket_tokens", {"model": "big"}) == 85


# J. The client bucket's Retry-After ----------------------------------------------------------------------------------

def test_the_client_bucket_says_how_long_to_wait(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, client_bucket=Bucket(capacity=1, refill_per_s=0.25))
    post(c)
    res = post(c)
    assert res.status_code == 429 and res.headers["Retry-After"] == "4"
    assert res.headers["retry-after-ms"] == "4000" and res.get_json()["error"]["code"] == "rate_limit_exceeded"


# L. Durations --------------------------------------------------------------------------------------------------------

def test_load_and_queue_time_are_recorded_and_cold_loads_counted(r, clock, fake, tmp_path):
    fake.completion = {"big": {"load_s": 3.7, "prompt_eval_s": 0.2, "eval_s": 1.0, "total_s": 6.0,
                               "latency_s": 6.0}}
    c, m, log = make(r, clock, fake, tmp_path)
    first = post(c).get_json()["gateway"]["attempts"][0]
    assert first["load_s"] == 3.7 and first["queue_s"] == 1.1
    assert json.loads(log.read_text())["attempts"][0]["load_s"] == 3.7
    assert metric(m, "gatewise_cold_loads_total", {"model": "big"}) == 1
    fake.completion = {"big": {"load_s": 0.12}}
    post(c)
    assert metric(m, "gatewise_cold_loads_total", {"model": "big"}) == 1


# M. The call log -----------------------------------------------------------------------------------------------------

def test_a_call_log_that_cannot_be_written_does_not_cost_the_answer(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, call_log_path=str(tmp_path))  # a directory: open() fails
    assert post(c).status_code == 200
    assert metric(m, "gatewise_calllog_errors_total", {}) == 1


def test_a_lone_surrogate_in_a_logged_prompt_still_gives_a_200_and_a_valid_line(r, clock, fake, tmp_path):
    c, m, log = make(r, clock, fake, tmp_path, log_bodies=True)
    res = c.post("/v1/chat/completions", data='{"messages": [{"role": "user", "content": "hi \\ud83d"}]}',
                 content_type="application/json")
    assert res.status_code == 200
    rec = json.loads(log.read_text())
    assert rec["messages"][0]["content"] == "hi \ud83d"


def test_the_call_log_records_the_new_fields(r, clock, fake, tmp_path):
    fake.capabilities = {"small": ["completion"]}
    c, m, log = make(r, clock, fake, tmp_path)
    post(c, model="small", think=True, response_format={"type": "json_object"})
    rec = json.loads(log.read_text())
    assert rec["done_reason"] == "stop" and rec["finish_reason"] == "stop"
    assert rec["params"]["format"] == "json" and rec["params"]["think"] is True
    assert rec["attempts"][0]["think_dropped"] is True and rec["think_sent"] is None


# api-13. A client that went away -------------------------------------------------------------------------------------

def test_no_fallback_starts_for_a_client_that_went_away(r, clock, fake, tmp_path):
    fake.behavior = {"big": "error"}
    c, m, log = make(r, clock, fake, tmp_path)
    gone = iter([False, True])
    res = c.post("/v1/chat/completions", json={"messages": MSGS, "max_tokens": 20},
                 environ_base={"waitress.client_disconnected": lambda: next(gone, True)})
    assert res.status_code == 499 and [x["model"] for x in fake.calls] == ["big"]
    rec = json.loads(log.read_text())
    assert rec["status"] == 499 and rec["outcome"] == "client_gone"
    assert metric(m, "gatewise_requests_total", {"served_model": "none", "outcome": "client_gone"}) == 1


def test_an_answer_nobody_received_is_logged_as_499(r, clock, fake, tmp_path):
    c, m, log = make(r, clock, fake, tmp_path)
    gone = iter([False, True])
    c.post("/v1/chat/completions", json={"messages": MSGS, "max_tokens": 20},
           environ_base={"waitress.client_disconnected": lambda: next(gone, True)})
    rec = json.loads(log.read_text())
    assert rec["status"] == 499 and rec["served"] == "big"
    assert metric(m, "gatewise_requests_total", {"served_model": "big", "outcome": "ok"}) == 0


# api-18. Health ------------------------------------------------------------------------------------------------------

def test_healthz_reports_each_chain_model(r, clock, fake, tmp_path):
    fake.tags_list = ["big", "mid"]
    c, m, _ = make(r, clock, fake, tmp_path)
    r.set("t:breaker:open:mid", 1, ex=30)
    res = c.get("/healthz")
    assert res.status_code == 200
    assert res.get_json()["models"] == {"big": {"present": True, "breaker_open": False},
                                        "mid": {"present": True, "breaker_open": True},
                                        "small": {"present": False, "breaker_open": False}}
    fake.tags_list = []
    assert c.get("/healthz").status_code == 503  # no chain model is pulled
    fake.tags_list = None
    assert c.get("/healthz").status_code == 503  # Ollama is down


def test_healthz_fails_when_ollama_goes_down_after_it_answered(r, clock, fake, tmp_path):
    """The check asks Ollama each time. A model list cached while Ollama was up must not report it as up later."""
    fake.tags_list = ["big", "mid", "extra:7b"]
    c, m, _ = make(r, clock, fake, tmp_path)
    assert c.get("/healthz").status_code == 200
    assert [x["id"] for x in c.get("/v1/models").get_json()["data"]] == [*CHAIN, "extra:7b"]  # cached now
    fake.tags_list = None
    calls = fake.tags_calls
    res = c.get("/healthz")
    assert res.status_code == 503 and fake.tags_calls == calls + 1
    body = res.get_json()
    assert body["redis"] is True and body["ollama"] is False
    assert body["models"] == {"big": {"present": False, "breaker_open": False},
                              "mid": {"present": False, "breaker_open": False},
                              "small": {"present": False, "breaker_open": False}}
    fake.tags_list = ["big", "mid"]
    assert c.get("/healthz").status_code == 200  # back up


def test_usage_is_what_the_model_counted(r, clock, fake, tmp_path):
    fake.behavior = {"big": lambda model, messages, params: Completion(
        content="x", prompt_tokens=7, completion_tokens=3, latency_s=0.01, done_reason="stop", usage_estimated=True)}
    c, m, log = make(r, clock, fake, tmp_path)
    assert post(c).get_json()["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    assert json.loads(log.read_text())["usage_estimated"] is True
    assert metric(m, "gatewise_tokens_total", {"model": "big", "kind": "completion"}) == 3


def test_upstream_errors_are_typed(r, clock, fake, tmp_path):
    e = UpstreamError("x", "too_long", n_prompt_tokens=10, n_ctx=5)
    assert (e.kind, e.n_prompt_tokens, e.n_ctx) == ("too_long", 10, 5)
