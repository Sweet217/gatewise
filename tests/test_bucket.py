from gateway.bucket import Breaker, Buckets
from gateway.config import Bucket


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
