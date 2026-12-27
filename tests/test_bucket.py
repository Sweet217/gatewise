import threading

from gateway.bucket import Breaker, Buckets
from gateway.config import Bucket
from gateway.inflight import Ewma, Lease, Leases, Timing


def test_a_new_bucket_is_full_and_refuses_past_capacity(r, clock):
    b = Buckets(r, "t", clock)
    spec = Bucket(capacity=3, refill_per_s=1)
    assert [b.take("x", spec, 1).allowed for _ in range(4)] == [True, True, True, False]


def test_it_refills_at_its_rate_and_never_past_capacity(r, clock):
    b = Buckets(r, "t", clock)
    spec = Bucket(capacity=10, refill_per_s=2)
    assert b.take("x", spec, 10).allowed
    clock.advance(2)  # 4 tokens back
    assert not b.take("x", spec, 5).allowed
    assert b.take("x", spec, 4).allowed
    clock.advance(1000)
    assert b.take("x", spec, 0).tokens_left == 10


def test_a_refusal_says_how_long_until_the_cost_fits(r, clock):
    b = Buckets(r, "t", clock)
    spec = Bucket(capacity=10, refill_per_s=2)
    b.take("x", spec, 10)
    t = b.take("x", spec, 3)
    assert not t.allowed and t.retry_after_ms == 1500


def test_a_cost_bigger_than_the_bucket_can_never_fit(r, clock):
    t = Buckets(r, "t", clock).take("x", Bucket(capacity=10, refill_per_s=2), 11)
    assert not t.allowed and t.retry_after_ms == -1


def test_a_refund_gives_tokens_back_up_to_capacity(r, clock):
    b = Buckets(r, "t", clock)
    spec = Bucket(capacity=10, refill_per_s=0.001)
    b.take("x", spec, 8)
    b.refund("x", spec, 5)
    assert b.take("x", spec, 0).tokens_left == 7
    b.refund("x", spec, 100)
    assert b.take("x", spec, 0).tokens_left == 10


def test_buckets_are_separate_per_name(r, clock):
    b = Buckets(r, "t", clock)
    spec = Bucket(capacity=1, refill_per_s=0.001)
    assert b.take("a", spec, 1).allowed and b.take("b", spec, 1).allowed
    assert not b.take("a", spec, 1).allowed


def test_the_breaker_opens_after_the_set_number_of_failures_then_closes(r):
    br = Breaker(r, "t", failures=2, window_s=60, cooldown_s=1)
    assert not br.failure("m") and not br.is_open("m")
    assert br.failure("m") and br.is_open("m")
    r.delete("t:breaker:open:m")  # the cooldown's TTL ran out
    assert not br.is_open("m")


def test_a_success_resets_the_failure_count(r):
    br = Breaker(r, "t", failures=2, window_s=60, cooldown_s=30)
    br.failure("m")
    br.success("m")
    assert not br.failure("m")


# Debt (item G) and refunds while in debt (RL-1) -------------------------------------------------------------------

def test_a_forced_charge_can_take_the_bucket_below_zero_and_later_calls_wait(r, clock):
    b = Buckets(r, "t", clock)
    spec = Bucket(capacity=100, refill_per_s=10)
    b.take("x", spec, 100)
    assert b.charge("x", spec, 50).tokens_left == -50
    t = b.take("x", spec, 10)
    assert not t.allowed and t.retry_after_ms == 6000  # repay 50, then 10 more, at 10 a second


def test_a_refund_smaller_than_the_debt_still_applies(r, clock):
    b = Buckets(r, "t", clock)
    spec = Bucket(capacity=100, refill_per_s=0.001)
    b.take("x", spec, 100)
    b.charge("x", spec, 300)
    assert b.refund("x", spec, 200).tokens_left == -100
    assert float(r.hget("t:bucket:x", "tokens")) == -100


def test_the_key_lives_long_enough_to_repay_the_debt(r, clock):
    b = Buckets(r, "t", clock)
    spec = Bucket(capacity=100, refill_per_s=1)
    b.take("x", spec, 100)
    b.charge("x", spec, 400)  # 500 below full at 1 a second: 500 s to repay
    assert r.ttl("t:bucket:x") >= 500


def test_a_clock_step_back_freezes_nothing(r, clock):
    b = Buckets(r, "t", clock)
    spec = Bucket(capacity=10, refill_per_s=1)
    b.take("x", spec, 10)
    clock.advance(-600)  # the clock stepped back 10 minutes
    assert not b.take("x", spec, 1).allowed
    clock.advance(2)  # refills go on from the new time instead of waiting 10 minutes
    assert b.take("x", spec, 2).allowed


def test_without_a_test_clock_the_bucket_uses_redis_time(r):
    b = Buckets(r, "t")
    spec = Bucket(capacity=10, refill_per_s=1)
    assert b.take("x", spec, 10).allowed
    seconds, micros = r.time()
    assert abs(float(r.hget("t:bucket:x", "ts")) - (seconds * 1000 + micros / 1000)) < 5000


# Breaker: one script, one opening under concurrency (RL-5), Retry-After from the cooldown (RL-6) -----------------

def test_concurrent_failures_open_the_breaker_exactly_once(r):
    br = Breaker(r, "t", failures=3, window_s=60, cooldown_s=30)
    barrier = threading.Barrier(8)
    opened = []

    def fail():
        barrier.wait()
        opened.append(br.failure("m"))

    threads = [threading.Thread(target=fail) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert opened.count(True) == 1
    assert br.is_open("m")


def test_a_failure_counter_always_has_a_ttl(r):
    br = Breaker(r, "t", failures=3, window_s=60, cooldown_s=30)
    br.failure("m")
    assert 0 < r.ttl("t:breaker:fails:m") <= 60


def test_failures_while_open_do_not_restart_the_cooldown(r):
    br = Breaker(r, "t", failures=1, window_s=60, cooldown_s=30)
    assert br.failure("m")
    r.pexpire("t:breaker:open:m", 5000)
    assert not br.failure("m")
    assert br.open_ms("m") <= 5000


def test_open_ms_is_the_time_left_in_the_cooldown(r):
    br = Breaker(r, "t", failures=1, window_s=60, cooldown_s=30)
    assert br.open_ms("m") == 0
    br.failure("m")
    assert 29_000 < br.open_ms("m") <= 30_000


# Leases (item F) ---------------------------------------------------------------------------------------------------

def test_leases_stop_at_the_limit_and_report_what_was_in_flight(r, clock):

    ls = Leases(r, "t", clock)
    assert [ls.acquire("m", f"c{i}", 2, 60_000) for i in range(3)] == [
        Lease(True, 0), Lease(True, 1), Lease(False, 2)]
    assert ls.release("m", "c0") == 1
    assert ls.acquire("m", "c3", 2, 60_000).acquired


def test_expired_leases_are_cleared_so_a_crashed_gateway_heals(r, clock):

    ls = Leases(r, "t", clock)
    ls.acquire("m", "crashed", 1, 150_000)
    assert not ls.acquire("m", "next", 1, 150_000).acquired
    clock.advance(151)
    assert ls.acquire("m", "next", 1, 150_000) == Lease(True, 0)


def test_the_lease_set_expires_and_its_ttl_is_never_shortened(r, clock):

    ls = Leases(r, "t", clock)
    ls.acquire("m", "long", 4, 150_000)
    ls.acquire("m", "short", 4, 40_000)
    assert 140_000 < r.pttl("t:inflight:m") <= 150_000


def test_concurrent_acquires_never_pass_the_limit(r, clock):

    ls = Leases(r, "t", clock)
    barrier = threading.Barrier(10)
    got = []

    def grab(i):
        barrier.wait()
        got.append(ls.acquire("m", f"c{i}", 3, 60_000).acquired)

    threads = [threading.Thread(target=grab, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got.count(True) == 3


def test_the_ewma_blends_new_samples_and_starts_unknown(r):

    e = Ewma(r, "t")
    assert e.get("m") == Timing(None, None, None)
    assert e.update("m", "run", 10) == 10
    assert e.update("m", "run", 20) == 12  # 10 + 0.2 x (20 - 10)
    assert e.get("m") == Timing(run=12.0)
    assert r.ttl("t:ewma:m") > 0


def test_several_averages_move_in_one_round_trip(r):

    e = Ewma(r, "t")
    assert e.update_all("m", {"run": 10, "per_token": 0.05}) == {"run": 10, "per_token": 0.05}
    assert e.update_all("m", {"run": 20, "cold": 4}) == {"run": 12, "cold": 4}
    assert e.get("m") == Timing(run=12.0, cold=4.0, per_token=0.05)
