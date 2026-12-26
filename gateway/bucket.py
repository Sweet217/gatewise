"""Token buckets and a circuit breaker in Redis.

The bucket check is one Lua script, so the read, refill and spend happen atomically even with many gateway threads
or processes sharing one Redis. The caller passes the clock (milliseconds) so tests can control time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import redis

from .config import Bucket

# KEYS[1] = bucket hash. ARGV = capacity, refill per second, now in ms, cost, ttl in seconds.
# The bucket starts full. Returns {allowed (0/1), tokens left after the call (as a string), ms until `cost` fits}.
_TAKE = """
local cap = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])
local state = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts = tonumber(state[2])
if tokens == nil then tokens = cap; ts = now end
if now > ts then tokens = math.min(cap, tokens + (now - ts) / 1000.0 * rate) end
local allowed = 0
local wait = 0
if cost <= tokens then
  tokens = math.min(cap, tokens - cost)
  allowed = 1
elseif cost > cap then
  wait = -1
elseif rate > 0 then
  wait = math.ceil((cost - tokens) / rate * 1000.0)
else
  wait = -1
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(math.max(now, ts)))
redis.call('EXPIRE', KEYS[1], ttl)
return {allowed, tostring(tokens), wait}
"""


@dataclass(frozen=True)
class Take:
    allowed: bool
    tokens_left: float
    retry_after_ms: int  # -1: the cost can never fit (bigger than the bucket, or no refill)


class Buckets:
    def __init__(self, r: redis.Redis, prefix: str, clock_ms: Callable[[], int] | None = None):
        self.r = r
        self.prefix = prefix
        self.clock_ms = clock_ms or (lambda: int(time.time() * 1000))
        self._take = r.register_script(_TAKE)

    def take(self, name: str, bucket: Bucket, cost: float) -> Take:
        ttl = int(max(60, bucket.capacity / bucket.refill_per_s * 2)) if bucket.refill_per_s > 0 else 3600
        allowed, left, wait = self._take(
            keys=[f"{self.prefix}:bucket:{name}"],
            args=[bucket.capacity, bucket.refill_per_s, self.clock_ms(), cost, ttl],
        )
        return Take(bool(int(allowed)), float(left), int(wait))

    def refund(self, name: str, bucket: Bucket, amount: float) -> None:
        """Give back tokens that were charged up front but not used (the estimate was higher than the real count)."""
        if amount > 0:
            self.take(name, bucket, -amount)


class Breaker:
    """Opens for `cooldown_s` after `failures` errors within `window_s`. State lives in Redis keys with TTLs."""

    def __init__(self, r: redis.Redis, prefix: str, failures: int, window_s: float, cooldown_s: float):
        self.r, self.prefix = r, prefix
        self.failures, self.window_s, self.cooldown_s = failures, window_s, cooldown_s

    def is_open(self, model: str) -> bool:
        return bool(self.r.exists(f"{self.prefix}:breaker:open:{model}"))

    def failure(self, model: str) -> bool:
        """Counts one failure; returns True when this failure opened the breaker."""
        key = f"{self.prefix}:breaker:fails:{model}"
        n = self.r.incr(key)
        if n == 1:
            self.r.expire(key, max(1, int(self.window_s)))
        if n >= self.failures:
            self.r.set(f"{self.prefix}:breaker:open:{model}", 1, ex=max(1, int(self.cooldown_s)))
            self.r.delete(key)
            return True
        return False

    def success(self, model: str) -> None:
        self.r.delete(f"{self.prefix}:breaker:fails:{model}")
