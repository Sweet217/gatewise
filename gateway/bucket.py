"""Token buckets and a circuit breaker in Redis.

Each operation is one Lua script, so the read, refill and write happen atomically even with many gateway threads or
processes sharing one Redis. The scripts take the time from Redis itself (TIME), so every gateway process uses one
clock and a clock step on one host cannot freeze or double a refill. Tests pass their own clock instead.

Only commands that exist in Redis 7.4 are used (the compose file runs 7.4; the tests may run a newer server).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import redis

from .config import Bucket

# Lua snippet: `now` in ms from ARGV (tests) or from Redis TIME (live).
NOW = """
local now = tonumber(ARGV[%d])
if now == nil then
  local t = redis.call('TIME')
  now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
end
"""

# KEYS[1] = bucket hash. ARGV = mode, capacity, refill per second, amount, now in ms (or "" for Redis time).
# mode "take" spends `amount` only if it fits. "refund" gives `amount` back, up to capacity. "force" charges `amount`
# even below zero: that is debt (only model buckets get it). Nothing waits for the debt to be repaid: until it is, a
# take that does not fit is refused at once, and the router sends the call to the next model or answers 429 with
# Retry-After. The bucket starts full.
# Returns {allowed (0/1), tokens left after the call (as a string), ms until `amount` fits (-1: never)}.
_BUCKET = NOW % 5 + """
local mode = ARGV[1]
local cap = tonumber(ARGV[2])
local rate = tonumber(ARGV[3])
local amount = tonumber(ARGV[4])
local state = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts = tonumber(state[2])
if tokens == nil or ts == nil then tokens = cap; ts = now end
-- If now < ts the clock stepped back: restart from now with no refill, so refills go on from here.
if now > ts then tokens = math.min(cap, tokens + (now - ts) / 1000.0 * rate) end
local allowed = 1
local wait = 0
if mode == 'take' then
  if amount <= tokens then
    tokens = tokens - amount
  else
    allowed = 0
    if amount > cap then wait = -1 else wait = math.ceil((amount - tokens) / rate * 1000.0) end
  end
elseif mode == 'refund' then
  tokens = math.min(cap, tokens + amount)
else
  tokens = math.min(cap, tokens - amount)
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
-- Keep the key until the bucket is surely full again, so an expired key (which restarts full) never forgives debt.
redis.call('EXPIRE', KEYS[1], math.max(60, math.ceil((cap - tokens) / rate * 2)))
return {allowed, tostring(tokens), wait}
"""

# KEYS[1] = failure counter, KEYS[2] = open flag. ARGV = window s, failures, cooldown s.
# One script, so a crash cannot leave a counter without its TTL, and SET NX makes exactly one of many concurrent
# failures the one that opened the breaker (and later failures do not restart the cooldown).
_FAILURE = """
local n = redis.call('INCR', KEYS[1])
if n == 1 then redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1])) end
if n >= tonumber(ARGV[2]) then
  redis.call('DEL', KEYS[1])
  if redis.call('SET', KEYS[2], '1', 'EX', tonumber(ARGV[3]), 'NX') then return 1 end
end
return 0
"""


@dataclass(frozen=True)
class Take:
    allowed: bool
    tokens_left: float
    retry_after_ms: int  # -1: the cost can never fit (bigger than the whole bucket)


class Buckets:
    def __init__(self, r: redis.Redis, prefix: str, clock_ms: Callable[[], int] | None = None):
        self.r = r
        self.prefix = prefix
        self.clock_ms = clock_ms  # None: Redis TIME
        self._script = r.register_script(_BUCKET)

    def _run(self, mode: str, name: str, bucket: Bucket, amount: float) -> Take:
        now = self.clock_ms() if self.clock_ms else ""
        allowed, left, wait = self._script(keys=[f"{self.prefix}:bucket:{name}"],
                                           args=[mode, bucket.capacity, bucket.refill_per_s, amount, now])
        return Take(bool(int(allowed)), float(left), int(wait))

    def take(self, name: str, bucket: Bucket, cost: float) -> Take:
        return self._run("take", name, bucket, cost)

    def refund(self, name: str, bucket: Bucket, amount: float) -> Take:
        """Give back tokens that were charged up front but not used (the estimate was higher than the real count).
        Always applied, even when the bucket is in debt."""
        return self._run("refund", name, bucket, max(0.0, amount))

    def charge(self, name: str, bucket: Bucket, amount: float) -> Take:
        """Charge tokens the estimate missed (the real count was higher), even if that takes the bucket below zero."""
        return self._run("force", name, bucket, max(0.0, amount))


class Breaker:
    """Opens for `cooldown_s` after `failures` errors within `window_s`. State lives in Redis keys with TTLs."""

    def __init__(self, r: redis.Redis, prefix: str, failures: int, window_s: float, cooldown_s: float):
        self.r, self.prefix = r, prefix
        self.failures, self.window_s, self.cooldown_s = failures, window_s, cooldown_s
        self._failure = r.register_script(_FAILURE)

    def _open_key(self, model: str) -> str:
        return f"{self.prefix}:breaker:open:{model}"

    def open_ms(self, model: str) -> int:
        """Milliseconds until the breaker closes; 0 when it is closed."""
        ms = self.r.pttl(self._open_key(model))
        if ms == -2:
            return 0
        return ms if ms > 0 else int(self.cooldown_s * 1000)

    def is_open(self, model: str) -> bool:
        return self.open_ms(model) > 0

    def failure(self, model: str) -> bool:
        """Counts one failure; returns True only for the failure that opened the breaker."""
        return bool(self._failure(keys=[f"{self.prefix}:breaker:fails:{model}", self._open_key(model)],
                                  args=[max(1, int(self.window_s)), self.failures, max(1, int(self.cooldown_s))]))

    def success(self, model: str) -> None:
        self.r.delete(f"{self.prefix}:breaker:fails:{model}")
