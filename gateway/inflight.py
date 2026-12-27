"""How busy each model is: in-flight leases and moving averages of each model's timings, both in Redis.

Ollama runs one request per model at a time and queues the rest, and the queue wait counts against the gateway's
timeout. So the gateway keeps its own count of calls in flight per model, shared by every gateway process.

A lease is a member of a sorted set, scored by when it expires. Acquiring one first removes expired leases, so a
gateway that crashed mid call heals itself once its leases run out. Every write is one Lua script (so two threads
cannot both take the last slot) and uses Redis TIME unless a test passes its own clock. Redis 7.4 commands only.

Leases, averages and warm-up flags describe the Ollama instance, not one experiment, so they use the shared prefix
(GATEWISE_SHARED_PREFIX). Two gateways in front of one Ollama must see each other's calls, because they fill the
same queue.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import redis

from .bucket import NOW

# KEYS[1] = lease set. ARGV = mode, call id, limit, lease ms, now in ms (or "").
# acquire: returns {1 if acquired else 0, leases in flight before this one}. release and count: {0, leases left}.
_LEASE = NOW % 5 + """
local mode = ARGV[1]
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now)
if mode == 'release' then redis.call('ZREM', KEYS[1], ARGV[2]) end
local n = redis.call('ZCARD', KEYS[1])
if mode ~= 'acquire' then return {0, n} end
if n >= tonumber(ARGV[3]) then return {0, n} end
local lease = tonumber(ARGV[4])
redis.call('ZADD', KEYS[1], now + lease, ARGV[2])
-- Never shorten the key's TTL: it must outlive the longest lease in the set.
if redis.call('PTTL', KEYS[1]) < lease then redis.call('PEXPIRE', KEYS[1], lease) end
return {1, n}
"""

# KEYS[1] = hash of averages. ARGV = alpha, ttl s, then field and sample pairs. Returns the new averages in order.
_EWMA = """
local alpha = tonumber(ARGV[1])
local out = {}
for i = 3, #ARGV, 2 do
  local cur = tonumber(redis.call('HGET', KEYS[1], ARGV[i]))
  local x = tonumber(ARGV[i + 1])
  if cur ~= nil then x = cur + alpha * (x - cur) end
  redis.call('HSET', KEYS[1], ARGV[i], tostring(x))
  out[#out + 1] = tostring(x)
end
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
return out
"""

EWMA_ALPHA = 0.2
EWMA_TTL_S = 86_400  # an average a day old describes a different load; start again without one


@dataclass(frozen=True)
class Lease:
    acquired: bool
    inflight_before: int  # leases on this model just before this one (or when it was refused)


@dataclass(frozen=True)
class Timing:
    """A model's averages, each None until a real sample exists.

    run        seconds a call spends running (prompt eval plus generation, without queue wait or load)
    cold       seconds a cold load takes
    per_token  run seconds per completion token, so a short request is not judged by the length of a long one
    """

    run: float | None = None
    cold: float | None = None
    per_token: float | None = None


class Leases:
    def __init__(self, r: redis.Redis, prefix: str, clock_ms: Callable[[], int] | None = None):
        self.r, self.prefix, self.clock_ms = r, prefix, clock_ms
        self._script = r.register_script(_LEASE)

    def _run(self, mode: str, model: str, call_id: str = "", limit: int = 0, lease_ms: int = 0) -> tuple[int, int]:
        now = self.clock_ms() if self.clock_ms else ""
        ok, n = self._script(keys=[f"{self.prefix}:inflight:{model}"], args=[mode, call_id, limit, lease_ms, now])
        return int(ok), int(n)

    def acquire(self, model: str, call_id: str, limit: int, lease_ms: int) -> Lease:
        ok, n = self._run("acquire", model, call_id, limit, lease_ms)
        return Lease(bool(ok), n)

    def release(self, model: str, call_id: str) -> int:
        """Returns the leases still in flight on the model."""
        return self._run("release", model, call_id)[1]

    def count(self, model: str) -> int:
        return self._run("count", model)[1]

    def claim(self, name: str, ttl_s: int) -> bool:
        """A one-off flag (SET NX with a TTL), so only one gateway process starts something, such as a warm-up."""
        return bool(self.r.set(f"{self.prefix}:{name}", "1", ex=ttl_s, nx=True))

    def claimed(self, name: str) -> bool:
        return bool(self.r.exists(f"{self.prefix}:{name}"))


class Ewma:
    """Per model averages (see Timing). Only real samples move them; no sample means unknown."""

    FIELDS = ("run", "cold", "per_token")

    def __init__(self, r: redis.Redis, prefix: str, alpha: float = EWMA_ALPHA):
        self.r, self.prefix, self.alpha = r, prefix, alpha
        self._script = r.register_script(_EWMA)

    def _key(self, model: str) -> str:
        return f"{self.prefix}:ewma:{model}"

    def get(self, model: str) -> Timing:
        values = self.r.hmget(self._key(model), *self.FIELDS)
        return Timing(*(float(v) if v is not None else None for v in values))

    def update_all(self, model: str, samples: dict[str, float]) -> dict[str, float]:
        """Blend several samples in one round trip. Returns the new averages."""
        args: list = [self.alpha, EWMA_TTL_S]
        for name, sample in samples.items():
            args += [name, sample]
        out = self._script(keys=[self._key(model)], args=args)
        return {name: float(v) for name, v in zip(samples, out)}

    def update(self, model: str, field: str, sample: float) -> float:
        return self.update_all(model, {field: sample})[field]
