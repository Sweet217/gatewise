"""Live check of the gateway against the real local Ollama and the real Redis.

Run: cd <repo> && uv run python notes/probes/livecheck_small_models.py

Safety:
  * key_prefix and shared_prefix are both "gatewise-livecheck". shared_prefix defaults to "gatewise", so setting only
    key_prefix would write leases, timing averages and warm-up flags into the running gateway's keys.
  * Every Redis command the app sends goes through GuardedRedis, which refuses any key outside "gatewise-livecheck:".
  * The upstream wrapper refuses qwen3:32b, so it can never be called or warmed.
  * Only "gatewise-livecheck:*" keys are deleted (at the start, at the end, and the bucket / timing keys between
    checks whose leftover state would change the next check).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import redis  # noqa: E402
from redis.backoff import NoBackoff  # noqa: E402
from redis.retry import Retry  # noqa: E402

from gateway.app import create_app  # noqa: E402
from gateway.config import Bucket, Config  # noqa: E402
from gateway.metrics import Metrics  # noqa: E402
from gateway.upstream import Ollama, UpstreamError  # noqa: E402

HERE = os.path.join(tempfile.gettempdir(), "gatewise-livecheck")
PREFIX = "gatewise-livecheck"
CHAIN = ("qwen3:8b", "qwen2.5:1.5b")
FORBIDDEN_MODEL = "qwen3:32b"
CALL_LOG = os.path.join(HERE, "calls.jsonl")
RESULTS = os.path.join(HERE, "results.json")


# Guards ------------------------------------------------------------------------------------------------------------

class KeyGuardError(RuntimeError):
    pass


class GuardedRedis(redis.Redis):
    """Refuses any command whose keys are outside the livecheck prefix."""

    def execute_command(self, *args, **options):
        name = str(args[0]).upper()
        if name in ("EVALSHA", "EVAL"):
            keys = args[3:3 + int(args[2])]
        elif name in ("PING", "SCRIPT LOAD", "TIME"):
            keys = ()
        elif name in ("DEL", "EXISTS", "UNLINK"):
            keys = args[1:]
        else:
            keys = args[1:2]
        for k in keys:
            k = k.decode() if isinstance(k, bytes) else str(k)
            if not k.startswith(PREFIX + ":"):
                raise KeyGuardError(f"refused {name} on key {k!r}")
        return super().execute_command(*args, **options)


def guarded_redis() -> GuardedRedis:
    return GuardedRedis.from_url("redis://127.0.0.1:6379/0", socket_timeout=0.5, socket_connect_timeout=0.5,
                                 retry=Retry(NoBackoff(), 0))


class Recording(Ollama):
    """The real Ollama client, recording every chat call and refusing the 21 GB model."""

    def __init__(self, *a, hide_caps: bool = False, **kw):
        super().__init__(*a, **kw)
        self.calls: list[dict] = []
        self.lock = threading.Lock()
        self.hide_caps = hide_caps

    def chat(self, model, messages, params, *, timeout_s, num_ctx=None):
        if model == FORBIDDEN_MODEL:
            raise RuntimeError("livecheck refuses to call qwen3:32b")
        rec = {"model": model, "think": params.think, "format": params.format is not None, "num_ctx": num_ctx,
               "timeout_s": round(timeout_s, 3), "max_tokens": params.max_tokens}
        t = time.perf_counter()
        try:
            c = super().chat(model, messages, params, timeout_s=timeout_s, num_ctx=num_ctx)
            rec.update(result="ok", prompt_tokens=c.prompt_tokens, completion_tokens=c.completion_tokens,
                       load_s=c.load_s, queue_s=round(c.queue_s, 3))
            return c
        except UpstreamError as e:
            rec.update(result=e.kind, error=str(e)[:200])
            raise
        finally:
            rec["secs"] = round(time.perf_counter() - t, 3)
            with self.lock:
                self.calls.append(rec)

    def warm(self, model, num_ctx, timeout_s=300.0):
        if model == FORBIDDEN_MODEL:
            raise RuntimeError("livecheck refuses to warm qwen3:32b")
        with self.lock:
            self.calls.append({"model": model, "warm": True, "num_ctx": num_ctx})
        return super().warm(model, num_ctx, timeout_s)

    def show(self, model, timeout_s=2.0):
        if self.hide_caps:
            return None  # as if /api/show failed, to exercise the reactive no_think path
        return super().show(model, timeout_s)


# Helpers -----------------------------------------------------------------------------------------------------------

INSPECT = redis.Redis.from_url("redis://127.0.0.1:6379/0", socket_timeout=2)
METRICS = Metrics()  # one registry across every app, so /metrics at the end shows the whole run
UPSTREAM = Recording("http://127.0.0.1:11434", pool_size=8)


def reset(pattern: str = "*") -> int:
    if not pattern:
        raise ValueError("empty pattern")
    keys = list(INSPECT.scan_iter(f"{PREFIX}:{pattern}", count=500))
    for k in keys:
        assert k.decode().startswith(PREFIX + ":"), k
    if keys:
        INSPECT.delete(*keys)
    return len(keys)


def base_cfg(**kw) -> Config:
    cfg = Config(chain=CHAIN, key_prefix=PREFIX, shared_prefix=PREFIX, call_log_path=CALL_LOG,
                 timeouts_s={"qwen3:8b": 90.0, "qwen2.5:1.5b": 60.0}, default_timeout_s=90.0,
                 client_bucket=Bucket(1000, 100), threads=16)
    return replace(cfg, **kw)


class App:
    def __init__(self, upstream: Recording | None = None, **cfg_kw):
        self.cfg = base_cfg(**cfg_kw)
        self.upstream = upstream or UPSTREAM
        self.app = create_app(self.cfg, r=guarded_redis(), upstream=self.upstream, metrics=METRICS)
        self.router = self.app.config["ROUTER"]
        self.breaker_failures: list[str] = []
        orig = self.router.breaker.failure

        def counted(model):
            self.breaker_failures.append(model)
            return orig(model)

        self.router.breaker.failure = counted

    def post(self, body: dict, headers: dict | None = None):
        h = {"X-Client-Id": "livecheck", "X-Experiment": "livecheck"}
        h.update(headers or {})
        t = time.perf_counter()
        resp = self.app.test_client().post("/v1/chat/completions", json=body, headers=h)
        return resp, round(time.perf_counter() - t, 3)


def ncalls() -> int:
    with UPSTREAM.lock:
        return len(UPSTREAM.calls)


def calls_since(n: int, up: Recording | None = None) -> list[dict]:
    up = up or UPSTREAM
    with up.lock:
        return list(up.calls[n:])


def summary(resp, secs) -> dict:
    data = resp.get_json(silent=True) or {}
    g = data.get("gateway") or {}
    out = {"status": resp.status_code, "secs": secs, "served_model": g.get("served_model"),
           "attempts": g.get("attempts"), "usage": data.get("usage")}
    if resp.status_code == 200:
        msg = data["choices"][0]["message"]
        out["content"] = msg.get("content", "")[:300]
        out["finish_reason"] = data["choices"][0]["finish_reason"]
        if "reasoning_content" in msg:
            out["reasoning_chars"] = len(msg["reasoning_content"])
            out["reasoning_head"] = msg["reasoning_content"][:120]
    else:
        out["error"] = data.get("error")
        out["headers"] = {k: v for k, v in resp.headers.items()
                          if k.lower() in ("retry-after", "retry-after-ms", "x-should-retry")}
        if g.get("context"):
            out["context"] = g["context"]
    return out


def breaker_keys() -> dict:
    out = {}
    for model in CHAIN:
        out[model] = {"fails": INSPECT.get(f"{PREFIX}:breaker:fails:{model}"),
                      "open": INSPECT.exists(f"{PREFIX}:breaker:open:{model}") == 1}
        if out[model]["fails"] is not None:
            out[model]["fails"] = int(out[model]["fails"])
    return out


CHECKS: list[dict] = []


def record(name: str, expected: str, observed: str, ok: bool, evidence: dict) -> None:
    CHECKS.append({"name": name, "expected": expected, "observed": observed, "pass": bool(ok), "evidence": evidence})
    print(f"\n=== {name}: {'PASS' if ok else 'FAIL'}\n  expected: {expected}\n  observed: {observed}")
    print("  evidence:", json.dumps(evidence, default=str)[:3000])


def guarded(name: str, expected: str, fn) -> None:
    try:
        fn()
    except Exception as e:  # a crash in one check must not hide the others
        import traceback
        traceback.print_exc()
        record(name, expected, f"the check crashed: {e.__class__.__name__}: {e}", False, {})


# Checks ------------------------------------------------------------------------------------------------------------

def check1():
    name, exp = "1 plain qwen3:8b think false", "200, served_model qwen3:8b, usage counted, no thinking"
    a = App()
    n = ncalls()
    resp, secs = a.post({"model": "qwen3:8b", "think": False, "max_tokens": 20, "temperature": 0,
                         "messages": [{"role": "user", "content": "Reply with the single word: ready"}]})
    s = summary(resp, secs)
    calls = calls_since(n)
    u = s.get("usage") or {}
    ok = (s["status"] == 200 and s["served_model"] == "qwen3:8b" and u.get("prompt_tokens", 0) > 0
          and u.get("completion_tokens", 0) > 0 and u.get("total_tokens") == u["prompt_tokens"] + u["completion_tokens"]
          and "reasoning_chars" not in s and len(calls) == 1 and calls[0]["think"] is False)
    record(name, exp, f"status {s['status']}, served {s['served_model']}, usage {u}, content {s.get('content')!r}, "
           f"think sent {calls[0]['think'] if calls else None}, {secs} s", ok, {"response": s, "ollama_calls": calls})


def check2():
    name = "2 think true falls back to qwen2.5 (think dropped, no breaker failure)"
    exp = ("qwen3:8b rate_limited (tiny bucket), qwen2.5:1.5b serves with 200, think_dropped true, "
           "think never sent to qwen2.5, no breaker failure counted")
    a = App(model_buckets={"qwen3:8b": Bucket(1, 0.001)})
    n = ncalls()
    resp, secs = a.post({"model": "qwen3:8b", "think": True, "max_tokens": 40, "temperature": 0,
                         "messages": [{"role": "user", "content": "What is the capital of France? One word."}]})
    s = summary(resp, secs)
    calls = calls_since(n)
    att = s.get("attempts") or []
    ok = (s["status"] == 200 and s["served_model"] == "qwen2.5:1.5b" and len(att) == 2
          and att[0]["model"] == "qwen3:8b" and att[0]["outcome"] == "rate_limited"
          and att[1]["outcome"] == "ok" and att[1].get("think_dropped") is True
          and [c["model"] for c in calls] == ["qwen2.5:1.5b"] and calls[0]["think"] is None
          and a.breaker_failures == [])
    record(name, exp, f"status {s['status']}, served {s['served_model']}, attempts "
           f"{[(x['model'], x['outcome'], x.get('retry_after_ms'), x.get('think_dropped')) for x in att]}, "
           f"Ollama calls {[(c['model'], c['think'], c['result']) for c in calls]}, breaker failures "
           f"{a.breaker_failures}, content {s.get('content')!r}", ok,
           {"response": s, "ollama_calls": calls, "breaker_keys": breaker_keys()})

    # 2b: the same, but /api/show cannot say what qwen2.5 can do, so think reaches Ollama and is refused with 400.
    name = "2b think refused by Ollama (capabilities unknown): retried without think inside one attempt"
    exp = ("qwen2.5:1.5b gets think true, Ollama 400 no_think, retried once without think, 200, one ok attempt "
           "with think_dropped, no breaker failure")
    reset("bucket:*")
    up = Recording("http://127.0.0.1:11434", pool_size=4, hide_caps=True)
    a = App(upstream=up, model_buckets={"qwen3:8b": Bucket(1, 0.001)})
    resp, secs = a.post({"model": "qwen3:8b", "think": True, "max_tokens": 40, "temperature": 0,
                         "messages": [{"role": "user", "content": "What is the capital of Italy? One word."}]})
    s = summary(resp, secs)
    calls = calls_since(0, up)
    att = s.get("attempts") or []
    ok = (s["status"] == 200 and s["served_model"] == "qwen2.5:1.5b" and len(att) == 2
          and att[1]["outcome"] == "ok" and att[1].get("think_dropped") is True
          and [(c["model"], c["think"], c["result"]) for c in calls] ==
          [("qwen2.5:1.5b", True, "no_think"), ("qwen2.5:1.5b", None, "ok")]
          and a.breaker_failures == [])
    record(name, exp, f"status {s['status']}, attempts "
           f"{[(x['model'], x['outcome'], x.get('think_dropped')) for x in att]}, Ollama calls "
           f"{[(c['model'], c['think'], c['result']) for c in calls]}, breaker failures {a.breaker_failures}", ok,
           {"response": s, "ollama_calls": calls})


def check3():
    name, exp = "3 reasoning_content for qwen3:8b with think true", \
        "200 from qwen3:8b, message.reasoning_content non-empty, content holds the answer 42"
    reset("bucket:*")  # check 2 left qwen3:8b's bucket at 1 token
    a = App()
    n = ncalls()
    resp, secs = a.post({"model": "qwen3:8b", "think": True, "max_tokens": 1500, "temperature": 0,
                         "messages": [{"role": "user", "content": "What is 17 + 25? Reply with just the number."}]})
    s = summary(resp, secs)
    calls = calls_since(n)
    ok = (s["status"] == 200 and s["served_model"] == "qwen3:8b" and s.get("reasoning_chars", 0) > 0
          and "42" in (s.get("content") or "") and len(calls) == 1 and calls[0]["think"] is True)
    record(name, exp, f"status {s['status']}, served {s['served_model']}, reasoning_content "
           f"{s.get('reasoning_chars')} chars, content {s.get('content')!r}, usage {s.get('usage')}, "
           f"finish {s.get('finish_reason')}, {secs} s", ok, {"response": s, "ollama_calls": calls})


def check5():
    name = "5 response_format json_object and json_schema"
    exp = "both 200 with content that json.loads parses; the schema answer has the required keys and types"
    a = App()
    n = ncalls()
    r1, s1 = a.post({"model": "qwen3:8b", "think": False, "max_tokens": 150, "temperature": 0,
                     "response_format": {"type": "json_object"},
                     "messages": [{"role": "user", "content": "Describe a fictional cat as a JSON object with keys "
                                                              "name (string) and age (integer). Output only JSON."}]})
    schema = {"type": "object", "properties": {"city": {"type": "string"}, "country": {"type": "string"},
                                               "population": {"type": "integer"}},
              "required": ["city", "country", "population"]}
    r2, s2 = a.post({"model": "qwen3:8b", "think": False, "max_tokens": 150, "temperature": 0,
                     "response_format": {"type": "json_schema", "json_schema": {"name": "city", "schema": schema}},
                     "messages": [{"role": "user", "content": "Describe Paris as JSON."}]})
    out, ok = {}, True
    for label, resp, secs in (("json_object", r1, s1), ("json_schema", r2, s2)):
        s = summary(resp, secs)
        parsed, err = None, None
        if s["status"] == 200:
            data = resp.get_json()
            try:
                parsed = json.loads(data["choices"][0]["message"]["content"])
            except ValueError as e:
                err = str(e)
        good = s["status"] == 200 and isinstance(parsed, dict) and s["served_model"] == "qwen3:8b"
        if label == "json_schema":
            good = good and isinstance(parsed.get("city"), str) and isinstance(parsed.get("country"), str) \
                and isinstance(parsed.get("population"), int) and not isinstance(parsed.get("population"), bool)
        ok = ok and good
        out[label] = {"status": s["status"], "served": s["served_model"], "parsed": parsed, "parse_error": err,
                      "secs": secs, "ok": good}
    calls = calls_since(n)
    ok = ok and all(c["format"] for c in calls)
    record(name, exp, "; ".join(f"{k}: status {v['status']}, parsed {v['parsed']}" for k, v in out.items()), ok,
           {"results": out, "ollama_calls": calls})


def check8():
    name = "8 refusals (negative max_tokens, image part, stream, tools) and text-part list content"
    exp = "four 400s with no Ollama call; list content with text parts is joined and answered with 200"
    a = App()
    msgs = [{"role": "user", "content": "hi"}]
    cases = {
        "negative max_tokens": {"model": "qwen3:8b", "max_tokens": -5, "messages": msgs},
        "image part": {"model": "qwen3:8b", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "What is in this picture?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]},
        "stream true": {"model": "qwen3:8b", "stream": True, "messages": msgs},
        "tools": {"model": "qwen3:8b", "messages": msgs, "tools": [
            {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}]},
    }
    out, ok = {}, True
    n = ncalls()
    for label, body in cases.items():
        resp, secs = a.post(body)
        e = (resp.get_json(silent=True) or {}).get("error") or {}
        out[label] = {"status": resp.status_code, "code": e.get("code"), "param": e.get("param"),
                      "message": e.get("message")}
        ok = ok and resp.status_code == 400
    refused_calls = calls_since(n)
    ok = ok and refused_calls == []
    n = ncalls()
    resp, secs = a.post({"model": "qwen2.5:1.5b", "max_tokens": 20, "temperature": 0, "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Reply with the single word: hello."},
                                     {"type": "text", "text": "Nothing else."}]}]})
    s = summary(resp, secs)
    calls = calls_since(n)
    out["text parts"] = {"status": s["status"], "served": s["served_model"], "content": s.get("content")}
    ok = ok and s["status"] == 200 and len(calls) == 1
    record(name, exp, "; ".join(f"{k}: {v['status']} {v.get('code') or ''} {v.get('param') or ''}".strip()
                                for k, v in out.items()) + f"; text parts answer {s.get('content')!r}; Ollama calls "
           f"for the refusals: {len(refused_calls)}", ok, {"results": out, "ollama_calls": calls})


def check6():
    name = "6 busy fallback with max inflight 1 on qwen3:8b"
    exp = ("one call served by qwen3:8b, the other by qwen2.5:1.5b after a qwen3:8b busy attempt; no lease left "
           "in either sorted set; gatewise_inflight back to 0")
    a = App(max_inflight={"qwen3:8b": 1})
    results: dict = {}

    def go(label, body):
        resp, secs = a.post(body)
        results[label] = summary(resp, secs)

    long_body = {"model": "qwen3:8b", "think": False, "max_tokens": 220, "temperature": 0, "messages": [
        {"role": "user", "content": "Write a 150 word paragraph about the history of the bicycle."}]}
    short_body = {"model": "qwen3:8b", "think": False, "max_tokens": 10, "temperature": 0, "messages": [
        {"role": "user", "content": "Name one colour. One word."}]}
    ta = threading.Thread(target=go, args=("A", long_body))
    tb = threading.Thread(target=go, args=("B", short_body))
    ta.start()
    time.sleep(0.7)
    leases_mid = {m: INSPECT.zcard(f"{PREFIX}:inflight:{m}") for m in CHAIN}
    tb.start()
    tb.join(200)
    ta.join(200)
    leases_after = {m: INSPECT.zcard(f"{PREFIX}:inflight:{m}") for m in CHAIN}
    key_exists = {m: INSPECT.exists(f"{PREFIX}:inflight:{m}") == 1 for m in CHAIN}
    gauge = {m: METRICS.registry.get_sample_value("gatewise_inflight", {"model": m}) for m in CHAIN}
    served = sorted((v["served_model"] for v in results.values()), key=str)
    busy = [v for v in results.values() if any(x["outcome"] == "busy" and x["model"] == "qwen3:8b"
                                               for x in v.get("attempts") or [])]
    ok = (all(v["status"] == 200 for v in results.values()) and served == ["qwen2.5:1.5b", "qwen3:8b"]
          and len(busy) == 1 and busy[0]["served_model"] == "qwen2.5:1.5b"
          and all(n == 0 for n in leases_after.values()) and all(g == 0 for g in gauge.values()))
    record(name, exp, f"statuses {[v['status'] for v in results.values()]}, served {served}, attempts "
           f"{ {k: [(x['model'], x['outcome'], x.get('detail', '')) for x in v.get('attempts') or []] for k, v in results.items()} }, "
           f"leases while A ran {leases_mid}, after {leases_after} (key exists {key_exists}), inflight gauge {gauge}",
           ok, {"results": results})


def check7():
    long_body = {"model": "qwen3:8b", "think": False, "max_tokens": 2000, "temperature": 0, "messages": [
        {"role": "user", "content": "Write a 1500 word essay about the history of bridges."}]}
    # 7a: with the timing averages the earlier checks measured. The router may refuse before calling (too_slow).
    name = "7a X-Deadline-Ms 300 on a long generation (timing averages known)"
    exp = "504, no breaker failure, fast (about the deadline or less)"
    a = App()
    n = ncalls()
    before = breaker_keys()
    resp, secs = a.post(long_body, {"X-Deadline-Ms": "300"})
    s = summary(resp, secs)
    calls = calls_since(n)
    after = breaker_keys()
    ok = s["status"] == 504 and a.breaker_failures == [] and secs < 2.0 and \
        all(after[m]["fails"] is None and not after[m]["open"] for m in CHAIN)
    record(name, exp, f"status {s['status']} {((s.get('error') or {}).get('code'))}, attempts "
           f"{[(x['model'], x['outcome'], x.get('detail', '')[:90]) for x in s.get('attempts') or []]}, headers "
           f"{s.get('headers')}, {secs} s, Ollama calls {[(c['model'], c['result'], c['secs']) for c in calls]}, "
           f"breaker failures {a.breaker_failures}", ok,
           {"response": s, "ollama_calls": calls, "breaker_before": before, "breaker_after": after})

    # 7b: no timing averages, so the router does call qwen3:8b and the 300 ms deadline cuts the real call.
    name = "7b X-Deadline-Ms 300 on a long generation (no timing averages: the real call is cut)"
    exp = "504 deadline_exceeded after about 0.3 s, qwen3:8b attempt outcome deadline, no breaker failure"
    reset("ewma:*")
    a = App()
    n = ncalls()
    resp, secs = a.post(long_body, {"X-Deadline-Ms": "300"})
    s = summary(resp, secs)
    calls = calls_since(n)
    after = breaker_keys()
    att = s.get("attempts") or []
    ok = (s["status"] == 504 and (s.get("error") or {}).get("code") == "deadline_exceeded"
          and att and att[0]["model"] == "qwen3:8b" and att[0]["outcome"] == "deadline"
          and len(calls) == 1 and calls[0]["result"] == "timeout" and a.breaker_failures == []
          and secs < 1.5 and all(after[m]["fails"] is None and not after[m]["open"] for m in CHAIN))
    # Ollama should stop the abandoned generation: a short call right after should not wait behind 2000 tokens.
    n2 = ncalls()
    r2, s2 = a.post({"model": "qwen3:8b", "think": False, "max_tokens": 5, "temperature": 0,
                     "messages": [{"role": "user", "content": "Say OK."}]})
    follow = calls_since(n2)
    record(name, exp, f"status {s['status']} {((s.get('error') or {}).get('code'))}, attempts "
           f"{[(x['model'], x['outcome'], x.get('latency_ms')) for x in att]}, headers {s.get('headers')}, {secs} s, "
           f"Ollama call {[(c['model'], c['result'], c['timeout_s'], c['secs']) for c in calls]}, breaker failures "
           f"{a.breaker_failures}; follow-up short call {r2.status_code} in {s2} s "
           f"(queue_s {follow[0].get('queue_s') if follow else None})", ok,
           {"response": s, "ollama_calls": calls, "breaker_after": after, "follow_up": follow})


def long_prompt(target_chars: int = 30_000) -> list[dict]:
    sentences = [
        "The river runs past the old mill, and the farmers watch the water rise every spring.",
        "A small bird sat on the fence and sang while the sun went down behind the green hills.",
        "In the town square the baker opened his shop early, and the smell of bread filled the street.",
        "Children walked to school along the narrow road, talking about the games they would play later.",
        "The library kept its doors open late in winter, so people could read by the warm fire inside.",
    ]
    text, i = [], 0
    while sum(len(t) + 1 for t in text) < target_chars:
        text.append(sentences[i % len(sentences)])
        i += 1
    filler = " ".join(text)
    return [{"role": "system", "content": "The secret word is PINEAPPLE. Remember it."},
            {"role": "user", "content": "Here is a long story to skim.\n\n" + filler},
            {"role": "user", "content": "What is the secret word from the system message? Reply with the word only."}]


def check4():
    msgs = long_prompt()
    chars = sum(len(m["content"]) for m in msgs)
    body = {"model": "qwen3:8b", "think": False, "max_tokens": 64, "temperature": 0, "messages": msgs}
    name = "4a about 30,000 characters with num_ctx 4096 for every model"
    exp = ("refused with outcome context_overflow (the task text said 413; the README and status.py say 400 "
           "context_length_exceeded), both attempts too_long, Ollama never called")
    a = App()
    n = ncalls()
    resp, secs = a.post(body)
    s = summary(resp, secs)
    calls = calls_since(n)
    att = s.get("attempts") or []
    last = None
    with open(CALL_LOG) as f:
        for line in f:
            last = json.loads(line)
    outcome = last.get("outcome") if last else None
    ok = (s["status"] in (400, 413) and outcome == "context_overflow" and calls == []
          and [x["outcome"] for x in att] == ["too_long", "too_long"])
    record(name, exp, f"{chars} characters: status {s['status']} code {(s.get('error') or {}).get('code')}, "
           f"call log outcome {outcome}, attempts {[(x['model'], x['outcome'], x.get('prompt_tokens'), x.get('num_ctx'), x.get('exact')) for x in att]}, "
           f"Ollama calls {len(calls)}, {secs} s, message {(s.get('error') or {}).get('message')!r}", ok,
           {"response": s})

    name = "4b same prompt with num_ctx 16384 for qwen2.5:1.5b only"
    exp = "200 served by qwen2.5:1.5b, qwen3:8b attempt too_long (estimated), one Ollama call with num_ctx 16384"
    a = App(num_ctx={"qwen2.5:1.5b": 16384})
    n = ncalls()
    resp, secs = a.post(body)
    s = summary(resp, secs)
    calls = calls_since(n)
    att = s.get("attempts") or []
    ok = (s["status"] == 200 and s["served_model"] == "qwen2.5:1.5b" and len(att) == 2
          and att[0]["model"] == "qwen3:8b" and att[0]["outcome"] == "too_long" and att[1]["outcome"] == "ok"
          and [(c["model"], c["num_ctx"]) for c in calls] == [("qwen2.5:1.5b", 16384)])
    record(name, exp, f"status {s['status']}, served {s['served_model']}, attempts "
           f"{[(x['model'], x['outcome'], x.get('prompt_tokens'), x.get('num_ctx'), x.get('load_s')) for x in att]}, "
           f"usage {s.get('usage')}, answer {s.get('content')!r} (secret word PINEAPPLE), Ollama calls "
           f"{[(c['model'], c['num_ctx'], c['result'], c.get('prompt_tokens'), c['secs']) for c in calls]}", ok,
           {"response": s, "ollama_calls": calls, "chars": chars})


def check9():
    name = "9 /v1/models and /metrics"
    exp = ("/v1/models lists every model Ollama has (chain first); /metrics has gatewise_inflight and the new "
           "attempt and request outcomes, with the counts this run produced")
    a = App()
    c = a.app.test_client()
    models = c.get("/v1/models").get_json()
    ids = [d["id"] for d in models["data"]]
    tags = UPSTREAM.tags() or []
    text = c.get("/metrics").get_data(as_text=True)
    reg = METRICS.registry

    def val(name, labels):
        return reg.get_sample_value(name, labels)

    counts = {
        "attempts busy qwen3:8b": val("gatewise_attempts_total", {"model": "qwen3:8b", "outcome": "busy"}),
        "attempts too_long qwen3:8b": val("gatewise_attempts_total", {"model": "qwen3:8b", "outcome": "too_long"}),
        "attempts too_long qwen2.5": val("gatewise_attempts_total", {"model": "qwen2.5:1.5b", "outcome": "too_long"}),
        "attempts rate_limited qwen3:8b": val("gatewise_attempts_total",
                                              {"model": "qwen3:8b", "outcome": "rate_limited"}),
        "attempts deadline qwen3:8b": val("gatewise_attempts_total", {"model": "qwen3:8b", "outcome": "deadline"}),
        "attempts too_slow qwen3:8b": val("gatewise_attempts_total", {"model": "qwen3:8b", "outcome": "too_slow"}),
        "requests none context_overflow": val("gatewise_requests_total",
                                              {"served_model": "none", "outcome": "context_overflow"}),
        "requests none invalid_request": val("gatewise_requests_total",
                                             {"served_model": "none", "outcome": "invalid_request"}),
        "requests none deadline": val("gatewise_requests_total", {"served_model": "none", "outcome": "deadline"}),
        "requests qwen2.5 fallback": val("gatewise_requests_total",
                                         {"served_model": "qwen2.5:1.5b", "outcome": "fallback"}),
        "fallbacks 8b->2.5 busy": val("gatewise_fallbacks_total",
                                      {"from_model": "qwen3:8b", "to_model": "qwen2.5:1.5b", "reason": "busy"}),
        "fallbacks 8b->2.5 too_long": val("gatewise_fallbacks_total",
                                          {"from_model": "qwen3:8b", "to_model": "qwen2.5:1.5b", "reason": "too_long"}),
        "inflight qwen3:8b": val("gatewise_inflight", {"model": "qwen3:8b"}),
        "breaker opened qwen3:8b": val("gatewise_breaker_opened_total", {"model": "qwen3:8b"}),
        "breaker opened qwen2.5": val("gatewise_breaker_opened_total", {"model": "qwen2.5:1.5b"}),
    }
    series = {s: (s in text) for s in [
        'gatewise_inflight{model="qwen3:8b"}', 'outcome="busy"', 'outcome="cold"', 'outcome="too_slow"',
        'outcome="too_long"', 'outcome="unsupported"', 'outcome="bad_request"', 'outcome="not_found"',
        'outcome="context_overflow"', 'outcome="client_gone"', 'gatewise_cold_loads_total', 'gatewise_warmups_total']}
    ok = (ids[:2] == list(CHAIN) and set(tags) <= set(ids) and all(series.values())
          and (counts["attempts busy qwen3:8b"] or 0) >= 1 and (counts["requests none context_overflow"] or 0) >= 1
          and counts["inflight qwen3:8b"] == 0)
    record(name, exp, f"/v1/models ids {ids} (Ollama tags {tags}); series present {series}; counts {counts}", ok,
           {"ids": ids, "series": series, "counts": counts})


def check_calllog():
    rows = [json.loads(line) for line in open(CALL_LOG)]
    outcomes: dict = {}
    for row in rows:
        outcomes[row["outcome"]] = outcomes.get(row["outcome"], 0) + 1
    bad_prefix = [r for r in rows if r.get("served") == FORBIDDEN_MODEL or any(
        a.get("model") == FORBIDDEN_MODEL for a in r.get("attempts") or [])]
    name = "extra: call log"
    exp = "one line per chat request, every outcome recorded, no qwen3:32b anywhere"
    ok = len(rows) > 0 and not bad_prefix
    record(name, exp, f"{len(rows)} lines, outcomes {outcomes}, qwen3:32b mentions {len(bad_prefix)}", ok,
           {"outcomes": outcomes})


def main():
    if os.path.exists(CALL_LOG):
        os.remove(CALL_LOG)
    print("deleted livecheck keys at start:", reset())
    print("models loaded at start:", UPSTREAM.ps())
    t0 = time.time()
    plan = [("1", check1), ("2", check2), ("3", check3), ("5", check5), ("8", check8), ("6", check6),
            ("7", check7), ("4", check4), ("9", check9), ("log", check_calllog)]
    for label, fn in plan:
        guarded(f"check {label}", "see the check", fn)
    # 4b loaded qwen2.5:1.5b with num_ctx 16384. Load it back at 4096, the size the running gateway uses, so its next
    # call does not pay a reload.
    took = UPSTREAM.warm("qwen2.5:1.5b", 4096, timeout_s=60)
    print(f"\nreloaded qwen2.5:1.5b at num_ctx 4096 in {took} s")
    print("models loaded at end:", UPSTREAM.ps())
    left = reset()
    remaining = list(INSPECT.scan_iter(f"{PREFIX}:*"))
    print(f"deleted livecheck keys at end: {left}; remaining: {len(remaining)}")
    with UPSTREAM.lock:
        forbidden = [c for c in UPSTREAM.calls if c["model"] == FORBIDDEN_MODEL]
    out = {"ran_at": time.strftime("%Y-%m-%d %H:%M:%S"), "secs": round(time.time() - t0, 1), "checks": CHECKS,
           "ollama_calls": UPSTREAM.calls, "qwen3_32b_calls": len(forbidden), "keys_left": len(remaining)}
    with open(RESULTS, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\n{sum(c['pass'] for c in CHECKS)}/{len(CHECKS)} passed in {out['secs']} s; results in {RESULTS}")


if __name__ == "__main__":
    main()
