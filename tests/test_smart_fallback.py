"""Item F and the routing findings: busy-aware fallback with in-flight leases, run-time averages, exclusive model
groups and cold models. Busy state is seeded in Redis directly (OPS-11), with real-thread tests at the end."""

import threading
import time

from gateway.config import Bucket
from gateway.inflight import Leases
from gateway.upstream import Completion
from test_gateway import CHAIN, make, metric, post


def seed_leases(r, clock, model, n, ttl_s=600):
    r.zadd(f"t:inflight:{model}", {f"other-{i}": clock() + ttl_s * 1000 for i in range(n)})


def seed_ewma(r, model, run=None, cold=None, per_token=None):
    for field, value in (("run", run), ("cold", cold), ("per_token", per_token)):
        if value is not None:
            r.hset(f"t:ewma:{model}", field, value)


def outcomes(res):
    return [a["outcome"] for a in res.get_json()["gateway"]["attempts"]]


def test_a_model_at_its_cap_is_busy_and_nothing_is_charged(r, clock, fake, tmp_path):
    seed_leases(r, clock, "big", 4)
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c)
    assert res.get_json()["model"] == "mid" and outcomes(res) == ["busy", "ok"]
    assert "the cap is 4" in res.get_json()["gateway"]["attempts"][0]["detail"]
    assert r.keys("t:bucket:model:big") == []
    assert metric(m, "gatewise_fallbacks_total", {"from_model": "big", "to_model": "mid", "reason": "busy"}) == 1


def test_the_cap_is_set_per_model(r, clock, fake, tmp_path):
    seed_leases(r, clock, "big", 1)
    c, m, _ = make(r, clock, fake, tmp_path, max_inflight={"big": 1})
    assert outcomes(post(c)) == ["busy", "ok"]
    c, m, _ = make(r, clock, fake, tmp_path, default_max_inflight=2)
    assert outcomes(post(c)) == ["ok"]


def test_with_no_run_time_measured_only_the_cap_applies(r, clock, fake, tmp_path):
    seed_leases(r, clock, "big", 3)
    c, m, _ = make(r, clock, fake, tmp_path)
    assert outcomes(post(c, headers={"X-Deadline-Ms": "1000"})) == ["ok"]


def test_the_expected_wait_counts_this_calls_own_run_time(r, clock, fake, tmp_path):
    # About 50 s per call and a 120 s timeout: 2 can be in flight (the second ends at 100 s), a third would end at
    # 150 s and time out in the queue, so it is sent down the chain instead.
    seed_ewma(r, "big", run=50)
    c, m, _ = make(r, clock, fake, tmp_path)
    seed_leases(r, clock, "big", 1)
    assert outcomes(post(c)) == ["ok"]
    seed_leases(r, clock, "big", 2)
    res = post(c)
    assert outcomes(res) == ["busy", "ok"]
    assert "would not finish within 120.0 s" in res.get_json()["gateway"]["attempts"][0]["detail"]


def test_a_deadline_shorter_than_one_run_skips_an_idle_model_as_too_slow(r, clock, fake, tmp_path):
    seed_ewma(r, "big", run=48)
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c, headers={"X-Deadline-Ms": "20000"})
    assert res.get_json()["model"] == "mid" and outcomes(res) == ["too_slow", "ok"]
    assert [x["model"] for x in fake.calls] == ["mid"]
    assert metric(m, "gatewise_fallbacks_total", {"from_model": "big", "to_model": "mid", "reason": "too_slow"}) == 1


# F1. One long call must not keep an idle model away from short requests --------------------------------------------

def test_one_long_call_does_not_keep_short_requests_off_an_idle_model(r, clock, fake, tmp_path):
    # One 2,000-token call that ran 100 s is big's first sample, so its average run time is 100 s.
    fake.completion = {"big": {"prompt_eval_s": 0.5, "eval_s": 99.5, "latency_s": 100.0, "completion_tokens": 2000}}
    c, m, _ = make(r, clock, fake, tmp_path)
    assert outcomes(post(c, max_tokens=2000)) == ["ok"]
    assert float(r.hget("t:ewma:big", "run")) == 100.0 and float(r.hget("t:ewma:big", "per_token")) == 0.05
    # A request that may also write 2,000 tokens cannot finish in 30 s, and says so.
    res = post(c, max_tokens=2000, headers={"X-Deadline-Ms": "30000"})
    assert outcomes(res) == ["too_slow", "ok"]
    assert "about 100.0 s" in res.get_json()["gateway"]["attempts"][0]["detail"]
    # A 5-token request runs about 0.25 s at big's measured speed, so it is tried, and its samples pull the
    # average down. Before the fix every one of these was "busy" and the average never moved.
    fake.completion = {"big": {"prompt_eval_s": 0.05, "eval_s": 0.2, "latency_s": 0.3}}
    for _ in range(20):
        assert outcomes(post(c, max_tokens=5, headers={"X-Deadline-Ms": "30000"})) == ["ok"]
    assert float(r.hget("t:ewma:big", "run")) < 2
    assert outcomes(post(c, max_tokens=2000, headers={"X-Deadline-Ms": "30000"})) == ["ok"]


def test_the_queue_counts_calls_ahead_at_the_average_and_this_one_at_its_own_size(r, clock, fake, tmp_path):
    # 50 s per call on average, 0.1 s per token. Two calls ahead take about 100 s. A 20-token call (about 2 s)
    # still fits in the 120 s timeout behind them; a call as long as the average (50 s) does not.
    seed_ewma(r, "big", run=50, per_token=0.1)
    seed_leases(r, clock, "big", 2)
    c, m, _ = make(r, clock, fake, tmp_path)
    assert outcomes(post(c, max_tokens=20)) == ["ok"]
    res = post(c, max_tokens=1000)
    assert outcomes(res) == ["busy", "ok"]
    assert "2 calls in flight at about 50.0 s each, then this one (about 50.0 s)" in \
        res.get_json()["gateway"]["attempts"][0]["detail"]


def test_an_idle_chain_too_slow_for_the_deadline_answers_504_not_429(r, clock, fake, tmp_path):
    # Every model is idle, but each one's calls take longer than the 30 s the request has. A 429 with Retry-After
    # would promise that waiting helps; a retry with the same deadline is refused the same way.
    for k, run in (("big", 100), ("mid", 60), ("small", 40)):
        seed_ewma(r, k, run=run)
    c, m, log = make(r, clock, fake, tmp_path)
    res = post(c, headers={"X-Deadline-Ms": "30000"})
    assert res.status_code == 504 and outcomes(res) == ["too_slow", "too_slow", "too_slow"]
    assert "Retry-After" not in res.headers and res.headers["x-should-retry"] == "false"
    assert res.get_json()["error"]["code"] == "deadline_exceeded"
    assert metric(m, "gatewise_requests_total", {"served_model": "none", "outcome": "too_slow"}) == 1
    assert fake.calls == []
    # Without the deadline the timeout is the budget, and the first model takes it.
    assert outcomes(post(c)) == ["ok"]


def test_expired_leases_do_not_count(r, clock, fake, tmp_path):
    seed_leases(r, clock, "big", 4, ttl_s=60)
    clock.advance(61)
    c, m, _ = make(r, clock, fake, tmp_path)
    assert outcomes(post(c)) == ["ok"]


def test_the_lease_is_released_on_every_path(r, clock, fake, tmp_path):
    c, m, _ = make(r, clock, fake, tmp_path, model_buckets={"mid": Bucket(capacity=5, refill_per_s=1)})
    fake.behavior = {"big": "error"}
    post(c)  # big errors, mid is rate limited (after its lease), small answers
    for k in CHAIN:
        assert r.zcard(f"t:inflight:{k}") == 0
    assert metric(m, "gatewise_inflight", {"model": "big"}) == 0


def test_when_every_model_is_busy_the_answer_is_429_with_the_shortest_run_time(r, clock, fake, tmp_path):
    for k, run in zip(CHAIN, (40, 7.2, 3)):
        seed_leases(r, clock, k, 4)
        seed_ewma(r, k, run=run)
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c)
    assert res.status_code == 429 and res.headers["Retry-After"] == "3"
    assert metric(m, "gatewise_requests_total", {"served_model": "none", "outcome": "capacity"}) == 1


def test_busy_and_rate_limited_together_give_429_with_the_smaller_wait(r, clock, fake, tmp_path):
    seed_leases(r, clock, "big", 4)
    seed_ewma(r, "big", run=40)
    spec = Bucket(capacity=30, refill_per_s=10)
    c, m, _ = make(r, clock, fake, tmp_path, model_buckets={"mid": spec, "small": spec})
    from gateway.bucket import Buckets
    for k in ("mid", "small"):
        Buckets(r, "t", clock).take(f"model:{k}", spec, 30)
    res = post(c)
    assert res.status_code == 429 and res.headers["Retry-After"] == "3"


def test_the_run_time_average_uses_ollamas_durations_not_wall_time(r, clock, fake, tmp_path):
    # The wall time includes the wait in Ollama's queue; the run time is prompt eval plus generation.
    fake.completion = {"big": {"latency_s": 5.0, "load_s": 0.1, "prompt_eval_s": 0.2, "eval_s": 0.8,
                               "total_s": 5.0}}
    c, m, _ = make(r, clock, fake, tmp_path)
    post(c)
    post(c)
    assert float(r.hget("t:ewma:big", "run")) == 1.0
    assert r.hget("t:ewma:big", "cold") is None


def test_with_format_and_thinking_the_wall_time_is_used_only_when_nothing_was_queued(r, clock, fake, tmp_path):
    fake.completion = {"big": {"latency_s": 4.5, "load_s": 0.5, "prompt_eval_s": 0.1, "eval_s": 0.16,
                               "thinking": "x" * 500}}
    c, m, _ = make(r, clock, fake, tmp_path)
    post(c, response_format={"type": "json_object"})
    assert float(r.hget("t:ewma:big", "run")) == 4.0
    seed_leases(r, clock, "big", 1)
    fake.completion["big"]["latency_s"] = 20.0
    post(c, response_format={"type": "json_object"})
    assert float(r.hget("t:ewma:big", "run")) == 4.0  # queued: no sample


def test_a_cold_load_feeds_the_cold_average(r, clock, fake, tmp_path):
    fake.completion = {"big": {"load_s": 12.0, "prompt_eval_s": 0.5, "eval_s": 2.0}}
    c, m, _ = make(r, clock, fake, tmp_path)
    post(c)
    assert float(r.hget("t:ewma:big", "cold")) == 12.0


def test_a_load_reported_by_a_model_that_was_already_loaded_is_not_a_cold_load(r, clock, fake, tmp_path):
    fake.loaded = ["big"]
    fake.completion = {"big": {"load_s": 1.3, "prompt_eval_s": 0.5, "eval_s": 2.0}}
    c, m, _ = make(r, clock, fake, tmp_path)
    post(c)
    assert r.hget("t:ewma:big", "cold") is None
    assert metric(m, "gatewise_cold_loads_total", {"model": "big"}) == 0
    fake.loaded = []  # unloaded when the call starts: its load is a cold load (a new gateway, so no cached list)
    fake.completion["big"]["load_s"] = 12.0
    c, m, _ = make(r, clock, fake, tmp_path)
    post(c)
    assert float(r.hget("t:ewma:big", "cold")) == 12.0
    assert metric(m, "gatewise_cold_loads_total", {"model": "big"}) == 1


def test_a_reload_after_admission_still_counts(r, clock, fake, tmp_path):
    # big is listed as loaded when the call is admitted, then mid (its group) unloads it before Ollama runs the
    # call, so the call waits for a real load. Calls to a model that really was loaded reported at most 1.48 s in the call logs.
    fake.loaded = ["big"]
    fake.completion = {"big": {"load_s": 12.0, "prompt_eval_s": 0.5, "eval_s": 2.0}}
    c, m, _ = make(r, clock, fake, tmp_path, exclusive=(("big", "mid"),))
    res = post(c)
    assert res.get_json()["gateway"]["attempts"][0]["resident"] is True
    assert float(r.hget("t:ewma:big", "cold")) == 12.0
    assert metric(m, "gatewise_cold_loads_total", {"model": "big"}) == 1


def test_any_load_over_1_s_clears_the_cached_loaded_list(r, clock, fake, tmp_path):
    # Even a load that is not counted as cold may have unloaded another model of the group, so /api/ps is asked
    # again on the next call instead of being trusted for 2 s. A load under 1 s keeps the cached list.
    asked = []
    fake.ps = lambda timeout_s=0.5: asked.append(1) or ["big"]
    fake.completion = {"big": {"load_s": 1.3, "prompt_eval_s": 0.5, "eval_s": 2.0}}
    c, m, _ = make(r, clock, fake, tmp_path)
    post(c)
    assert r.hget("t:ewma:big", "cold") is None and len(asked) == 1
    fake.completion["big"]["load_s"] = 0.2
    post(c)
    assert len(asked) == 2  # the 1.3 s load cleared the list
    post(c)
    assert len(asked) == 2  # the 0.2 s load did not


def test_waiting_for_another_model_in_the_group_to_unload_counts(r, clock, fake, tmp_path):
    # big and mid cannot be loaded together. big has 2 calls in flight at 50 s each, so mid would start only after
    # about 100 s; with a 30 s deadline it is skipped as busy, and small answers.
    seed_leases(r, clock, "big", 2)
    seed_ewma(r, "big", run=50)
    seed_ewma(r, "mid", run=1)
    c, m, _ = make(r, clock, fake, tmp_path, exclusive=(("big", "mid"),))
    res = post(c, model="mid", headers={"X-Deadline-Ms": "30000"})
    assert res.get_json()["model"] == "small" and outcomes(res) == ["busy", "ok"]
    assert "for big to unload" in res.get_json()["gateway"]["attempts"][0]["detail"]
    assert outcomes(post(c, model="mid")) == ["ok"]  # with the 120 s timeout as the budget it fits


def test_a_cold_model_with_too_little_time_is_skipped_and_warmed_once(r, clock, fake, tmp_path):
    fake.loaded = ["mid", "small"]
    seed_ewma(r, "big", run=5, cold=15)
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c, headers={"X-Deadline-Ms": "10000"})
    assert res.get_json()["model"] == "mid" and outcomes(res) == ["cold", "ok"]
    assert fake.warmed == [("big", 4096)]
    post(c, headers={"X-Deadline-Ms": "10000"})
    assert fake.warmed == [("big", 4096)]  # one warm-up, guarded across processes by a Redis flag
    assert metric(m, "gatewise_warmups_total", {"model": "big"}) == 1
    assert outcomes(post(c)) == ["ok"]  # with the full timeout the cold load fits


def test_a_cold_model_with_no_load_measured_is_tried_when_the_timeout_is_the_budget(r, clock, fake, tmp_path):
    fake.loaded = []
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c)
    assert outcomes(res) == ["ok"] and res.get_json()["gateway"]["attempts"][0]["resident"] is False
    assert fake.warmed == []


# F2 and F3. Cold models with a deadline ------------------------------------------------------------------------------

def test_a_cold_model_is_warmed_when_the_load_fits_but_load_plus_run_does_not(r, clock, fake, tmp_path):
    # 18 s left: the 15 s load fits, the 15 s load plus a 5 s call does not. Before the fix the model was refused
    # as "busy" with no warm-up, so it stayed cold for this traffic for good.
    fake.loaded = ["mid", "small"]
    seed_ewma(r, "big", run=5, cold=15)
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c, headers={"X-Deadline-Ms": "18000"})
    first = res.get_json()["gateway"]["attempts"][0]
    assert outcomes(res) == ["cold", "ok"] and first["retry_after_ms"] == 15000
    assert "cold load takes about 15.0 s and a call about 5.0 s" in first["detail"]
    assert fake.warmed == [("big", 4096)]


def test_a_cold_model_with_no_load_measured_is_warmed_instead_of_eating_the_deadline(r, clock, fake, tmp_path):
    # big is not loaded and its load time is unknown. Before the fix it was called, the load outlasted the 10 s
    # deadline, the chain ended with a 504 while mid sat loaded and idle, and nothing was learned.
    fake.loaded = ["mid", "small"]
    fake.behavior = {"big": "timeout"}
    fake.warm_s = 12.0  # the warm-up's load took 12 s
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c, headers={"X-Deadline-Ms": "10000"})
    assert res.status_code == 200 and res.get_json()["model"] == "mid" and outcomes(res) == ["cold", "ok"]
    assert "load time is not measured yet" in res.get_json()["gateway"]["attempts"][0]["detail"]
    assert [x["model"] for x in fake.calls] == ["mid"] and fake.warmed == [("big", 4096)]
    assert float(r.hget("t:ewma:big", "cold")) == 12.0  # the warm-up timed the load
    res = post(c, headers={"X-Deadline-Ms": "10000"})  # now the cold check has a number
    assert outcomes(res) == ["cold", "ok"] and res.get_json()["gateway"]["attempts"][0]["retry_after_ms"] == 12000
    assert fake.warmed == [("big", 4096)]


def test_the_last_model_is_tried_even_when_its_load_time_is_unknown(r, clock, fake, tmp_path):
    fake.loaded = []
    c, m, _ = make(r, clock, fake, tmp_path)
    res = post(c, headers={"X-Deadline-Ms": "10000"})
    assert outcomes(res) == ["cold", "cold", "ok"] and res.get_json()["model"] == "small"
    assert fake.warmed == [("big", 4096), ("mid", 4096)]


# F4. A warm-up must not unload the model the request falls back to -------------------------------------------------

def test_a_warm_up_never_unloads_a_loaded_model_of_its_group(r, clock, fake, tmp_path):
    # big and mid cannot be loaded together, and mid is loaded. Warming big would unload mid, the very model this
    # request goes to next, and mid's busy check could not see the load (it holds no lease).
    fake.loaded = ["mid", "small"]
    seed_ewma(r, "big", run=5, cold=15)
    c, m, _ = make(r, clock, fake, tmp_path, exclusive=(("big", "mid"),))
    res = post(c, headers={"X-Deadline-Ms": "10000"})
    assert res.get_json()["model"] == "mid" and outcomes(res) == ["cold", "ok"]
    assert "would unload mid" in res.get_json()["gateway"]["attempts"][0]["detail"]
    assert fake.warmed == [] and metric(m, "gatewise_warmups_total", {"model": "big"}) == 0


def test_a_warm_up_is_not_started_when_a_group_member_comes_next_in_the_chain(r, clock, fake, tmp_path):
    # Nothing of the group is loaded. Warming big would fight mid's load, and mid is where this request goes next.
    fake.loaded = ["small"]
    c, m, _ = make(r, clock, fake, tmp_path, exclusive=(("big", "mid"),))
    res = post(c, headers={"X-Deadline-Ms": "10000"})
    assert outcomes(res) == ["cold", "cold", "ok"]
    first, second = res.get_json()["gateway"]["attempts"][:2]
    assert "mid comes later in this request's chain" in first["detail"] and "warming it up" in second["detail"]
    assert fake.warmed == [("mid", 4096)]


def test_a_warm_up_waits_while_another_model_of_its_group_is_loading(r, clock, fake, tmp_path):
    fake.loaded = ["small"]
    r.set("t:warm:big", 1, ex=60)  # big is being warmed (by this or another gateway process)
    c, m, _ = make(r, clock, fake, tmp_path, exclusive=(("big", "mid"),))
    res = post(c, model="mid", headers={"X-Deadline-Ms": "10000"})
    assert outcomes(res) == ["cold", "ok"]
    assert "big is loading" in res.get_json()["gateway"]["attempts"][0]["detail"]
    assert fake.warmed == []


def test_concurrent_requests_see_each_others_leases(r, clock, fake, tmp_path):
    started, release = threading.Event(), threading.Event()

    def slow(model, messages, params):
        started.set()
        release.wait(5)
        return Completion(content="slow answer", prompt_tokens=10, completion_tokens=5, latency_s=1.0,
                          done_reason="stop")

    fake.behavior = {"big": slow}
    c, m, _ = make(r, clock, fake, tmp_path, max_inflight={"big": 1})
    results = {}
    t = threading.Thread(target=lambda: results.setdefault("first", post(c)))
    t.start()
    assert started.wait(5)
    assert metric(m, "gatewise_inflight", {"model": "big"}) == 1
    second = post(c)
    release.set()
    t.join(5)
    assert outcomes(second) == ["busy", "ok"]
    assert results["first"].get_json()["model"] == "big"
    assert r.zcard("t:inflight:big") == 0


# API-3. The lease outlives its attempt by 30 s ---------------------------------------------------------------------

def test_the_lease_lasts_the_attempts_budget_plus_30_s(r, clock, fake, tmp_path):
    # A lease much shorter than the call would expire mid call, the in-flight count would drop to 0, and the busy
    # check would let a whole burst into Ollama's queue.
    seen = []

    def look(model, messages, params):
        (member, score), = r.zrange("t:inflight:big", 0, -1, withscores=True)
        seen.append((score - clock(), r.pttl("t:inflight:big")))
        return Completion(content="x", prompt_tokens=10, completion_tokens=5, latency_s=0.01, done_reason="stop")

    fake.behavior = {"big": look}
    c, m, _ = make(r, clock, fake, tmp_path, timeouts_s={"big": 120})
    post(c)
    post(c, headers={"X-Deadline-Ms": "60000"})  # the deadline shortens the budget, and the lease with it
    (full, full_ttl), (short, short_ttl) = seen
    assert full == 150_000 and 149_000 < full_ttl <= 150_000
    assert 89_000 < short <= 90_000 and 88_000 < short_ttl <= 90_000


# RD-3. The in-flight gauge is this process's own count ------------------------------------------------------------

def test_the_inflight_gauge_is_exact_per_process(r, clock, fake, tmp_path):
    # Two gateway processes share Redis. Each used to copy the shared count into its gauge at its own last lease
    # operation, so A kept showing 1 call on an idle model after B's call ended.
    from conftest import FakeOllama
    started, go = threading.Event(), threading.Event()

    def slow(model, messages, params):
        started.set()
        go.wait(5)
        return Completion(content="slow", prompt_tokens=10, completion_tokens=5, latency_s=1.0, done_reason="stop")

    cb, mb, _ = make(r, clock, FakeOllama({"big": slow}), tmp_path / "b")
    ca, ma, _ = make(r, clock, fake, tmp_path / "a")
    t = threading.Thread(target=lambda: post(cb))
    t.start()
    assert started.wait(5)
    assert post(ca).get_json()["model"] == "big"  # A runs a whole call while B's is in flight
    assert metric(ma, "gatewise_inflight", {"model": "big"}) == 0
    assert metric(mb, "gatewise_inflight", {"model": "big"}) == 1
    go.set()
    t.join(5)
    assert r.zcard("t:inflight:big") == 0
    assert metric(ma, "gatewise_inflight", {"model": "big"}) == 0
    assert metric(mb, "gatewise_inflight", {"model": "big"}) == 0


def test_two_releases_out_of_order_leave_the_gauge_at_zero(r, clock, fake, tmp_path, monkeypatch):
    both, go = threading.Barrier(2), threading.Event()

    def slow(model, messages, params):
        both.wait(5)
        go.wait(5)
        return Completion(content="x", prompt_tokens=10, completion_tokens=5, latency_s=0.1, done_reason="stop")

    real, first = Leases.release, threading.Event()

    def release(self, model, call_id):
        n = real(self, model, call_id)
        if not first.is_set():  # the first thread to release is held up after Redis answered
            first.set()
            time.sleep(0.3)
        return n

    monkeypatch.setattr(Leases, "release", release)
    fake.behavior = {"big": slow}
    c, m, _ = make(r, clock, fake, tmp_path)
    threads = [threading.Thread(target=lambda: post(c)) for _ in range(2)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    go.set()
    for t in threads:
        t.join(5)
    assert r.zcard("t:inflight:big") == 0 and metric(m, "gatewise_inflight", {"model": "big"}) == 0


# RD-4. Gateways in front of one Ollama see each other's calls -------------------------------------------------------

def test_a_second_gateway_with_its_own_key_prefix_still_sees_the_first_ones_calls(r, clock, tmp_path):
    from conftest import FakeOllama
    started, go = threading.Event(), threading.Event()

    def slow(model, messages, params):
        started.set()
        go.wait(5)
        return Completion(content="x", prompt_tokens=10, completion_tokens=5, latency_s=1.0, done_reason="stop")

    shared = FakeOllama({"big": slow})  # one Ollama, so one queue per model
    live, _, _ = make(r, clock, shared, tmp_path / "a", key_prefix="live", max_inflight={"big": 1})
    exp, _, _ = make(r, clock, shared, tmp_path / "b", key_prefix="exp", max_inflight={"big": 1})
    t = threading.Thread(target=lambda: post(live))
    t.start()
    assert started.wait(5)
    res = post(exp)
    go.set()
    t.join(5)
    assert outcomes(res) == ["busy", "ok"]  # the experiment gateway sees the live one's call on big
    assert sum(1 for x in shared.calls if x["model"] == "big") == 1
    assert r.keys("live:bucket:*") and r.keys("exp:bucket:*")  # quotas stay separate
