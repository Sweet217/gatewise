"""Benchmarks for the write-up. Each experiment writes one JSON file to notes/results/article-bench/.

    uv run python bench/bench.py calibrate
    uv run python bench/bench.py overhead
    uv run python bench/bench.py burst          # qwen3:8b -> qwen2.5:1.5b, seven setups, bursts of 8, 16 and 32
    uv run python bench/bench.py burst32        # qwen3:32b -> qwen3:8b -> qwen2.5:1.5b, with and without EXCLUSIVE
    uv run python bench/bench.py overflow       # silent truncation vs the guard
    uv run python bench/bench.py overflow_control  # qwen2.5:1.5b on prompts that fit; qwen3:8b refusing cold and warm
    uv run python bench/bench.py estimator      # the 3 characters per token guard against real token counts
    uv run python bench/bench.py breaker        # a model that always times out, breaker on and off
    uv run python bench/bench.py ratelimit      # the client bucket and Retry-After
    uv run python bench/bench.py think          # qwen3 thinking left on by default vs think false

To run them all:

    uv run python bench/bench.py all            # every experiment above except overflow_control
    uv run python bench/bench.py overflow_control
    uv run python bench/overflow_sizes.py       # characters and guard estimates per overflow prompt (no model calls)

Several names can also be given at once (bench.py overflow estimator). With no name it runs calibrate.

Every gateway here runs in this process on its own port, with its own Redis key prefix (gwbench-<setup>), so the
gateway on :8000 and its buckets are not touched. Only local models are called.
"""

from __future__ import annotations

import json
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import replace

import redis
import requests
from waitress.server import create_server

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from gateway.app import create_app, make_redis  # noqa: E402
from gateway.config import Bucket, Config  # noqa: E402

OLLAMA = "http://127.0.0.1:11434"
OUT = os.path.join(ROOT, "notes", "results", "article-bench")
SMALL = ("qwen3:8b", "qwen2.5:1.5b")
FULL = ("qwen3:32b", "qwen3:8b", "qwen2.5:1.5b")
INSPECT = redis.Redis.from_url("redis://127.0.0.1:6379/0", socket_timeout=2)

TOPICS = [
    "a token bucket", "a circuit breaker", "a hash table", "TCP slow start", "a B-tree", "garbage collection",
    "a mutex", "DNS caching", "a bloom filter", "consistent hashing", "a load balancer", "an index in a database",
    "backpressure", "a write-ahead log", "a CPU cache", "a race condition", "eventual consistency", "a heap",
    "a message queue", "rate limiting", "a semaphore", "a trie", "copy on write", "a deadlock",
    "virtual memory", "a checksum", "idempotency", "a reverse proxy", "sharding", "a futex", "a ring buffer",
    "exponential backoff",
]


# Plumbing -----------------------------------------------------------------------------------------------------------

def now() -> float:
    return time.perf_counter()


def save(name: str, data: dict) -> str:
    os.makedirs(OUT, exist_ok=True)
    data = {"experiment": name, "written_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "env": env_info(), **data}
    path = os.path.join(OUT, f"{name}.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
    print("wrote", path)
    return path


def env_info() -> dict:
    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"machine": sh(["sysctl", "-n", "machdep.cpu.brand_string"]), "mem_bytes": sh(["sysctl", "-n", "hw.memsize"]),
            "macos": platform.mac_ver()[0], "ollama": requests.get(f"{OLLAMA}/api/version", timeout=5).json().get("version"),
            "python": platform.python_version()}


def reset(prefix: str) -> None:
    keys = list(INSPECT.scan_iter(f"{prefix}:*", count=1000))
    for k in keys:
        assert k.decode().startswith(prefix + ":")
    if keys:
        INSPECT.delete(*keys)


def leases(prefix: str) -> int:
    n = 0
    for k in INSPECT.scan_iter(f"{prefix}:inflight:*", count=1000):
        n += INSPECT.zcard(k)
    return n


class Gateway:
    """One gateway on its own port in this process."""

    def __init__(self, name: str, **kw):
        self.prefix = f"gwbench-{name}"
        reset(self.prefix)
        os.makedirs(os.path.join(OUT, "calllogs"), exist_ok=True)
        self.log = os.path.join(OUT, "calllogs", f"{name}.jsonl")
        if os.path.exists(self.log):
            os.remove(self.log)
        cfg = Config(key_prefix=self.prefix, shared_prefix=self.prefix, call_log_path=self.log,
                     client_bucket=Bucket(100_000, 10_000), threads=64,
                     model_buckets={m: Bucket(1_000_000, 100_000) for m in FULL})
        self.cfg = replace(cfg, **kw)
        app = create_app(self.cfg, r=make_redis(self.cfg))
        # The same server settings as gateway/__main__.py: lookahead 1 lets the app see a client that hung up.
        self.server = create_server(app, host="127.0.0.1", port=0, threads=self.cfg.threads,
                                    channel_request_lookahead=1, max_request_body_size=self.cfg.max_body_bytes + 65_536)
        self.url = f"http://127.0.0.1:{self.server.effective_port}"
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        try:
            self.server.run()
        except OSError:
            pass  # close() shuts the listening socket while the loop waits on it: expected at shutdown

    def drain(self, limit_s: float = 300) -> float:
        t = now()
        while leases(self.prefix) and now() - t < limit_s:
            time.sleep(0.25)
        return now() - t

    def close(self):
        self.server.close()


def messages(i: int) -> list[dict]:
    return [{"role": "user", "content": f"In two sentences, explain {TOPICS[i % len(TOPICS)]} to a new engineer."}]


def via_gateway(gw: Gateway, msgs, *, max_tokens=128, model="auto", deadline_ms=None, client_timeout=None,
                client="bench", think=False, seed=0, extra=None) -> dict:
    body = {"model": model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "seed": seed}
    if think is not None:
        body["think"] = think
    body.update(extra or {})
    headers = {"X-Client-Id": client, "X-Experiment": "article-bench"}
    if deadline_ms:
        headers["X-Deadline-Ms"] = str(deadline_ms)
    t = now()
    try:
        r = requests.post(f"{gw.url}/v1/chat/completions", json=body, headers=headers,
                          timeout=(5, client_timeout or 600))
    except requests.Timeout:
        return {"status": "client_timeout", "secs": now() - t}
    secs = now() - t
    try:
        data = r.json()
    except ValueError:
        data = {}
    out = {"status": r.status_code, "secs": secs, "retry_after": r.headers.get("Retry-After")}
    g = data.get("gateway") or {}
    if r.status_code == 200:
        msg = data["choices"][0]["message"]
        out.update(served=g.get("served_model"), fallback=g.get("fallback"), attempts=g.get("attempts"),
                   usage=data.get("usage"), finish=data["choices"][0]["finish_reason"],
                   content=msg.get("content", ""), reasoning=msg.get("reasoning_content"))
    else:
        err = data.get("error") or {}
        out.update(code=err.get("code"), message=(err.get("message") or "")[:300], attempts=g.get("attempts"))
    return out


def direct(model: str, msgs, *, max_tokens=128, client_timeout=None, num_ctx=4096, think=False, seed=0,
           truncate=None) -> dict:
    body = {"model": model, "messages": msgs, "stream": False,
            "options": {"num_predict": max_tokens, "temperature": 0, "seed": seed, "num_ctx": num_ctx}}
    if think is not None:
        body["think"] = think
    if truncate is not None:
        body["truncate"] = truncate
    t = now()
    try:
        r = requests.post(f"{OLLAMA}/api/chat", json=body, timeout=(5, client_timeout or 600))
    except requests.Timeout:
        return {"status": "client_timeout", "secs": now() - t}
    secs = now() - t
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    out = {"status": r.status_code, "secs": secs}
    if r.status_code == 200:
        m = data.get("message", {})
        out.update(served=model, content=m.get("content", ""), reasoning=m.get("thinking"),
                   prompt_tokens=data.get("prompt_eval_count"), completion_tokens=data.get("eval_count"),
                   done_reason=data.get("done_reason"), load_s=(data.get("load_duration") or 0) / 1e9,
                   total_s=(data.get("total_duration") or 0) / 1e9)
    else:
        out["error"] = (data.get("error") or r.text)[:300]
    return out


def warm(model: str, num_ctx: int = 4096) -> float:
    t = now()
    requests.post(f"{OLLAMA}/api/chat", json={"model": model, "messages": [], "options": {"num_ctx": num_ctx}},
                  timeout=600)
    return now() - t


def loaded() -> list[dict]:
    ps = requests.get(f"{OLLAMA}/api/ps", timeout=5).json().get("models", [])
    return [{"name": m["name"], "size_vram": m.get("size_vram"), "context_length": m.get("context_length")} for m in ps]


def unload(model: str) -> None:
    requests.post(f"{OLLAMA}/api/chat", json={"model": model, "messages": [], "keep_alive": 0}, timeout=60)


def burst(fn, n: int) -> list[dict]:
    """n calls at once. fn(i) -> result dict. Adds start offset and end time from the burst start."""
    out: list[dict | None] = [None] * n
    gate = threading.Barrier(n + 1)
    t0 = [0.0]

    def run(i):
        gate.wait()
        s = now()
        r = fn(i)
        r["i"], r["start"], r["end"] = i, s - t0[0], now() - t0[0]
        out[i] = r

    threads = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    t0[0] = now()
    gate.wait()
    for t in threads:
        t.join()
    return out  # type: ignore[return-value]


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summary(rows: list[dict], deadline_s: float) -> dict:
    ok = [r for r in rows if r["status"] == 200]
    in_time = [r for r in ok if r["secs"] <= deadline_s]
    served: dict[str, int] = {}
    for r in ok:
        served[r["served"]] = served.get(r["served"], 0) + 1
    statuses: dict[str, int] = {}
    for r in rows:
        statuses[str(r["status"])] = statuses.get(str(r["status"]), 0) + 1
    return {"n": len(rows), "answered": len(ok), "answered_in_deadline": len(in_time),
            "goodput": len(in_time) / len(rows), "statuses": statuses, "served": served,
            "p50_s": pct([r["secs"] for r in ok], 50), "p95_s": pct([r["secs"] for r in ok], 95),
            "max_s": max((r["secs"] for r in ok), default=None)}


# Experiments --------------------------------------------------------------------------------------------------------

def exp_calibrate():
    rows = []
    for model in FULL:
        unload(model)
    for model in FULL:
        cold = direct(model, messages(0), max_tokens=128)
        warm_runs = [direct(model, messages(i), max_tokens=128) for i in range(1, 6)]
        rows.append({"model": model, "cold": cold, "warm": warm_runs,
                     "warm_mean_s": statistics.mean(r["secs"] for r in warm_runs),
                     "tok_per_s": statistics.mean(r["completion_tokens"] / max(r["total_s"] - r["load_s"], 1e-9)
                                                  for r in warm_runs),
                     "loaded_after": loaded()})
        print(model, round(rows[-1]["warm_mean_s"], 2), "s warm,", round(cold["secs"], 1), "s cold")
    save("calibrate", {"max_tokens": 128, "rows": rows})


def exp_overhead(n: int = 100):
    """Sequential calls, alternating direct and through the gateway, on warm models."""
    gw = Gateway("overhead", chain=SMALL)
    res = {}
    for model, max_tokens in (("qwen2.5:1.5b", 16), ("qwen3:8b", 16)):
        warm(model)
        for _ in range(3):
            direct(model, messages(0), max_tokens=max_tokens)
            via_gateway(gw, messages(0), model=model, max_tokens=max_tokens)
        pairs = []
        for i in range(n):
            order = ("d", "g") if i % 2 == 0 else ("g", "d")
            row = {}
            for o in order:
                if o == "d":
                    row["direct"] = direct(model, messages(i), max_tokens=max_tokens)
                else:
                    row["gateway"] = via_gateway(gw, messages(i), model=model, max_tokens=max_tokens)
            pairs.append(row)
        d = [p["direct"]["secs"] for p in pairs]
        g = [p["gateway"]["secs"] for p in pairs]
        diff = [p["gateway"]["secs"] - p["direct"]["secs"] for p in pairs]
        res[model] = {"n": n, "max_tokens": max_tokens,
                      "direct_p50_ms": pct(d, 50) * 1e3, "direct_p95_ms": pct(d, 95) * 1e3,
                      "gateway_p50_ms": pct(g, 50) * 1e3, "gateway_p95_ms": pct(g, 95) * 1e3,
                      "added_p50_ms": pct(diff, 50) * 1e3, "added_p95_ms": pct(diff, 95) * 1e3,
                      "added_mean_ms": statistics.mean(diff) * 1e3,
                      "same_tokens": sum(1 for p in pairs if p["gateway"].get("usage", {}).get("completion_tokens")
                                         == p["direct"].get("completion_tokens")),
                      "pairs": pairs}
        print(model, {k: round(v, 1) for k, v in res[model].items() if k.endswith("_ms")})
    # Redis round trip, for scale
    r = make_redis(Config())
    t = now()
    for _ in range(1000):
        r.ping()
    res["redis_ping_us"] = (now() - t) / 1000 * 1e6
    gw.close()
    save("overhead", res)


SETUPS = {
    # name: (gateway settings or None for direct, deadline header in ms (None: not sent; the client always gives up at
    # the burst deadline))
    "direct": (None, None),
    "fallback_on_error": ({"default_max_inflight": 10_000, "default_timeout_s": 300.0}, None),
    "inflight_cap": ({"default_max_inflight": 4, "default_timeout_s": 300.0}, None),
    "deadline": ({"default_max_inflight": 10_000, "default_timeout_s": 300.0}, 10_000),
    "cap_and_deadline": ({"default_max_inflight": 4, "default_timeout_s": 300.0}, 10_000),
    # caps sized to each model's speed: qwen2.5:1.5b answers about 2.5 times faster than qwen3:8b
    "sized_caps": ({"max_inflight": {"qwen3:8b": 4, "qwen2.5:1.5b": 16}, "default_timeout_s": 300.0}, 10_000),
    "sized_caps_margin": ({"max_inflight": {"qwen3:8b": 4, "qwen2.5:1.5b": 16}, "default_timeout_s": 300.0}, 9_000),
}


def seed_timings(gw: Gateway, chain, max_tokens: int):
    """A few sequential calls per model, so the gateway has measured each model's call time before the burst."""
    for model in chain:
        for i in range(3):
            via_gateway(gw, messages(i), model=model, max_tokens=max_tokens)


def exp_burst(sizes=(8, 16, 32), reps=3, deadline_s=10.0, max_tokens=128):
    for m in SMALL:
        warm(m)
    results = {"chain": SMALL, "deadline_s": deadline_s, "max_tokens": max_tokens, "reps": reps,
               "setup_settings": {k: {"gateway": v[0], "deadline_header_ms": v[1]} for k, v in SETUPS.items()},
               "setups": {}}
    for name, (settings, header_ms) in SETUPS.items():
        gw = Gateway(f"burst-{name}", chain=SMALL, **settings) if settings else None
        if gw:
            seed_timings(gw, SMALL, max_tokens)
        per = {}
        for n in sizes:
            runs = []
            for rep in range(reps):
                if gw:
                    fn = (lambda i, gw=gw, n=n, rep=rep: via_gateway(
                        gw, messages(i + rep * n), max_tokens=max_tokens, client_timeout=deadline_s,
                        deadline_ms=header_ms, seed=i))
                else:
                    fn = (lambda i, n=n, rep=rep: direct(SMALL[0], messages(i + rep * n), max_tokens=max_tokens,
                                                         client_timeout=deadline_s, seed=i))
                rows = burst(fn, n)
                drained = gw.drain() if gw else 0.0
                time.sleep(2)
                s = summary(rows, deadline_s)
                runs.append({"rep": rep, "rows": rows, "summary": s, "drain_s": drained, "loaded": loaded(),
                             "deadline_header_ms": header_ms})
                print(name, n, rep, s["answered_in_deadline"], "/", n, "p95", s["p95_s"] and round(s["p95_s"], 1),
                      s["served"], s["statuses"])
            per[str(n)] = runs
        results["setups"][name] = per
        if gw:
            gw.close()
    save("burst", results)


def exp_burst32(n=8, reps=3, deadline_s=20.0, max_tokens=128):
    results = {"chain": FULL, "n": n, "deadline_s": deadline_s, "max_tokens": max_tokens, "setups": {}}
    for name, exclusive in (("no_exclusive", ()), ("exclusive_32b_8b", (("qwen3:32b", "qwen3:8b"),))):
        gw = Gateway(f"burst32-{name}", chain=FULL, default_max_inflight=4, default_timeout_s=300.0,
                     exclusive=exclusive)
        # Start from the same state each time: 32b and 1.5b loaded (they fit together), 8b not.
        unload("qwen3:8b")
        seed_timings(gw, ("qwen3:8b", "qwen2.5:1.5b", "qwen3:32b"), max_tokens)
        unload("qwen3:8b")
        warm("qwen3:32b")
        warm("qwen2.5:1.5b")
        runs = []
        for rep in range(reps):
            before = loaded()
            rows = burst(lambda i, rep=rep: via_gateway(gw, messages(i + rep * n), max_tokens=max_tokens,
                                                        client_timeout=deadline_s + 5,
                                                        deadline_ms=int(deadline_s * 1000), seed=i), n)
            drained = gw.drain()
            s = summary(rows, deadline_s)
            runs.append({"rep": rep, "rows": rows, "summary": s, "loaded_before": before, "loaded_after": loaded(),
                         "drain_s": drained})
            print(name, rep, s["answered_in_deadline"], "/", n, s["served"], s["statuses"],
                  [m["name"] for m in loaded()])
            # back to the start state
            unload("qwen3:8b")
            warm("qwen3:32b")
            warm("qwen2.5:1.5b")
            time.sleep(2)
        results["setups"][name] = runs
        gw.close()
    save("burst32", results)


INSTRUCTION = "You are a records assistant. Begin every answer with the exact word PINEAPPLE, then answer briefly."


def record_doc(n_records: int, needle_at: int, seed: int) -> tuple[str, str]:
    import random
    rnd = random.Random(seed)
    words = ["amber", "basil", "cedar", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kelp",
             "lumen", "maple", "nectar", "onyx", "pepper", "quartz", "raven", "saffron", "tundra"]
    lines, needle_val = [], None
    for k in range(n_records):
        val = f"{rnd.choice(words)}-{rnd.randint(100, 999)}"
        name = f"item-{seed}-{k:05d}"
        if k == needle_at:
            name, needle_val = "zeta-7", val
        lines.append(f"record {k}: key={name} value={val} owner={rnd.choice(words)} status={rnd.choice(['ok', 'hold', 'late'])}")
    return "\n".join(lines), needle_val


def overflow_prompts():
    """Each prompt: the instruction as a system message, a list of records with the needle in the first record,
    then the question. Sizes in records; about 22 tokens per record."""
    out = []
    for size in (60, 120, 160, 260, 400, 600, 1000):
        for s in range(4):
            doc, val = record_doc(size, 0, seed=size * 10 + s)
            msgs = [{"role": "system", "content": INSTRUCTION},
                    {"role": "user", "content": doc + "\n\nWhat is the value of the record whose key is zeta-7?"}]
            out.append({"records": size, "seed": s, "messages": msgs, "needle": val})
    return out


def judge(content: str, needle: str) -> dict:
    c = (content or "").strip()
    return {"instruction_kept": c.upper().startswith("PINEAPPLE"), "needle_found": needle in c}


def exp_overflow():
    prompts = overflow_prompts()
    # 1. Real token counts, with a context large enough for every prompt.
    unload("qwen3:8b")
    for p in prompts:
        r = direct("qwen3:8b", p["messages"], max_tokens=1, num_ctx=32768, truncate=False)
        p["real_prompt_tokens"] = r.get("prompt_tokens")
    unload("qwen3:8b")
    warm("qwen3:8b")
    # 2. Straight to Ollama at num_ctx 4096, as a client that does not know the context size would call it.
    for p in prompts:
        r = direct("qwen3:8b", p["messages"], max_tokens=64)
        p["direct"] = {**{k: r.get(k) for k in ("status", "secs", "prompt_tokens", "done_reason", "content")},
                       **judge(r.get("content", ""), p["needle"])}
    # 3. Through the gateway: qwen3:8b at 4096 first, then qwen2.5:1.5b at 16384.
    gw = Gateway("overflow", chain=SMALL, num_ctx={"qwen3:8b": 4096, "qwen2.5:1.5b": 16384})
    for p in prompts:
        r = via_gateway(gw, p["messages"], max_tokens=64)
        p["gateway"] = {**{k: r.get(k) for k in ("status", "secs", "served", "code", "message")},
                        "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                        "attempts": [{"model": a["model"], "outcome": a["outcome"]} for a in (r.get("attempts") or [])],
                        **(judge(r.get("content", ""), p["needle"]) if r["status"] == 200 else {})}
        print(p["records"], p["real_prompt_tokens"], "direct", p["direct"]["prompt_tokens"],
              p["direct"]["instruction_kept"], p["direct"]["needle_found"], "| gw", r["status"], r.get("served"),
              p["gateway"].get("instruction_kept"), p["gateway"].get("needle_found"))
    gw.close()
    unload("qwen2.5:1.5b")
    warm("qwen2.5:1.5b")
    for p in prompts:
        del p["messages"]
    save("overflow", {"instruction": INSTRUCTION, "prompts": prompts})


def estimator_corpus() -> dict[str, list[str]]:
    import base64
    import hashlib

    def chunks(text, size=6000, n=4):
        return [text[i * size:(i + 1) * size] for i in range(n) if len(text) >= (i + 1) * size]

    def read(*paths):
        return "\n\n".join(open(os.path.join(ROOT, p), encoding="utf-8").read() for p in paths)

    english = read("README.md", "notes/engineering-log.md", "notes/decisions.md")
    code = read(*[os.path.join("gateway", f) for f in sorted(os.listdir(os.path.join(ROOT, "gateway"))) if f.endswith(".py")])
    js = read("ops/grafana/dashboards/gateway.json")
    rnd = b"".join(hashlib.sha256(str(i).encode()).digest() for i in range(2000))
    return {"English prose (project docs)": chunks(english), "Python source": chunks(code),
            "JSON (dashboard)": chunks(js), "Hex digests": chunks(rnd.hex()),
            "Base64": chunks(base64.b64encode(rnd).decode())}


def exp_estimator():
    from gateway.router import guard_tokens
    rows = []
    unload("qwen2.5:1.5b")
    for kind, texts in estimator_corpus().items():
        for t in texts:
            msgs = [{"role": "user", "content": t}]
            real = direct("qwen3:8b", msgs, max_tokens=1, num_ctx=32768, truncate=False).get("prompt_tokens")
            est = guard_tokens(msgs, 3.0)
            rows.append({"kind": kind, "chars": len(t), "real_tokens": real, "estimate": est,
                         "chars_per_token": len(t) / real if real else None,
                         "over_estimate_pct": (est - real) / real * 100 if real else None})
            print(kind, len(t), real, est)
    unload("qwen3:8b")
    warm("qwen3:8b")
    warm("qwen2.5:1.5b")
    save("estimator", {"guard_chars_per_token": 3.0, "model": "qwen3:8b", "rows": rows})


def exp_breaker(n=40, gap_s=1.0):
    """qwen3:8b with a 0.6 s timeout (its calls take about 3 s), so every attempt on it fails."""
    res = {}
    for name, failures in (("breaker_on", 3), ("breaker_off", 10**9)):
        for m in SMALL:
            warm(m)
        gw = Gateway(f"breaker-{name}", chain=SMALL, timeouts_s={"qwen3:8b": 0.6, "qwen2.5:1.5b": 60.0},
                     breaker_failures=failures, breaker_window_s=60.0, breaker_cooldown_s=15.0)
        rows, t0 = [], now()
        for i in range(n):
            s = now()
            r = via_gateway(gw, messages(i), max_tokens=128)
            rows.append({"i": i, "t": s - t0, "secs": r["secs"], "status": r["status"], "served": r.get("served"),
                         "attempts": [{"model": a["model"], "outcome": a["outcome"], "latency_ms": a.get("latency_ms")}
                                      for a in (r.get("attempts") or [])]})
            time.sleep(max(0.0, gap_s - (now() - s)))
        wasted = sum(a["latency_ms"] or 0 for r in rows for a in r["attempts"] if a["model"] == "qwen3:8b") / 1e3
        tried = sum(1 for r in rows for a in r["attempts"] if a["model"] == "qwen3:8b" and a["outcome"] != "circuit_open")
        res[name] = {"rows": rows, "mean_s": statistics.mean(r["secs"] for r in rows),
                     "p95_s": pct([r["secs"] for r in rows], 95), "calls_to_failing_model": tried,
                     "seconds_spent_on_failing_model": wasted,
                     "answered": sum(1 for r in rows if r["status"] == 200)}
        print(name, {k: v for k, v in res[name].items() if k != "rows"})
        gw.close()
        time.sleep(3)
    save("breaker", {"n": n, "gap_s": gap_s, "cooldown_s": 15.0, **res})


def exp_ratelimit(n=20):
    gw = Gateway("ratelimit", chain=("qwen2.5:1.5b",), client_bucket=Bucket(5, 1.0))
    warm("qwen2.5:1.5b")
    # 1. A client that fires 20 requests back to back and ignores Retry-After.
    t0, fire = now(), []
    for i in range(n):
        r = via_gateway(gw, messages(i), max_tokens=8, client="greedy")
        fire.append({"i": i, "t": now() - t0, "status": r["status"], "retry_after": r.get("retry_after")})
    time.sleep(6)
    # 2. A client that waits as long as Retry-After says, then tries again.
    t0, polite, waits = now(), [], []
    for i in range(n):
        tries = 0
        while True:
            tries += 1
            r = via_gateway(gw, messages(i), max_tokens=8, client="polite")
            if r["status"] != 429:
                break
            w = float(r.get("retry_after") or 1)
            waits.append(w)
            time.sleep(w)
        polite.append({"i": i, "t": now() - t0, "status": r["status"], "tries": tries})
    # 3. Another client at the same time as a greedy one is not affected.
    def other():
        return [via_gateway(gw, messages(i), max_tokens=8, client="bystander")["status"] for i in range(5)]
    box = {}
    th = threading.Thread(target=lambda: box.setdefault("b", other()))
    th.start()
    greedy2 = [via_gateway(gw, messages(i), max_tokens=8, client="greedy2")["status"] for i in range(15)]
    th.join()
    gw.close()
    res = {"client_bucket": [5, 1.0], "greedy": fire, "greedy_ok": sum(1 for x in fire if x["status"] == 200),
           "polite": polite, "polite_total_s": polite[-1]["t"], "polite_extra_tries": sum(x["tries"] - 1 for x in polite),
           "polite_retry_after_values": waits, "bystander_statuses": box["b"], "greedy2_statuses": greedy2}
    print({k: v for k, v in res.items() if k not in ("greedy", "polite", "polite_retry_after_values")})
    save("ratelimit", res)


QUESTIONS = [
    "A train leaves at 14:05 and arrives at 17:50. How long is the trip in minutes?",
    "If 3 machines make 3 parts in 3 minutes, how many minutes do 9 machines need for 9 parts?",
    "What is 17 times 23?", "A shirt costs 40 dollars after a 20 percent discount. What was the price before?",
    "How many prime numbers are there between 10 and 30?", "What is the sum of the integers from 1 to 50?",
    "A rectangle has a perimeter of 30 and a width of 5. What is its area?",
    "If today is Tuesday, what day is it 100 days from now?", "What is 2 to the power of 12?",
    "How many seconds are in 3.5 hours?", "A car travels 150 km in 1.5 hours. What is its average speed in km/h?",
    "What is the remainder when 1000 is divided by 7?", "How many edges does a cube have?",
    "If x + 2x + 3x = 48, what is x?", "What is 15 percent of 260?", "How many minutes are in a week?",
    "A recipe needs 3 eggs for 4 people. How many eggs for 10 people?", "What is the next prime after 89?",
    "What is 1001 minus 457?", "How many diagonals does a hexagon have?",
]


def exp_think(max_tokens=256):
    gw = Gateway("think", chain=SMALL)
    warm("qwen3:8b")
    rows = []
    for mode in ("default", False):
        for i, q in enumerate(QUESTIONS):
            r = via_gateway(gw, [{"role": "user", "content": q + " Answer with the number only."}], model="qwen3:8b",
                            max_tokens=max_tokens, think=None if mode == "default" else False)
            rows.append({"mode": str(mode), "i": i, "status": r["status"], "secs": r["secs"], "finish": r.get("finish"),
                         "content_chars": len((r.get("content") or "").strip()),
                         "reasoning_chars": len(r.get("reasoning") or ""),
                         "completion_tokens": (r.get("usage") or {}).get("completion_tokens"),
                         "content": (r.get("content") or "")[:80]})
        sub = [x for x in rows if x["mode"] == str(mode)]
        print(mode, "empty", sum(1 for x in sub if x["content_chars"] == 0), "length",
              sum(1 for x in sub if x["finish"] == "length"), "mean s", round(statistics.mean(x["secs"] for x in sub), 2))
    gw.close()
    save("think", {"max_tokens": max_tokens, "model": "qwen3:8b", "rows": rows})


def exp_overflow_control():
    """Does qwen2.5:1.5b follow the system instruction on prompts that fit easily? Separates the model from the length."""
    rows = []
    for p in overflow_prompts():
        if p["records"] not in (60, 120, 160):
            continue
        r = direct("qwen2.5:1.5b", p["messages"], max_tokens=64, num_ctx=16384, truncate=False)
        rows.append({"records": p["records"], "seed": p["seed"], "status": r["status"], "prompt_tokens": r.get("prompt_tokens"),
                     "content": (r.get("content") or "")[:120], **judge(r.get("content", ""), p["needle"])})
        print(rows[-1]["records"], rows[-1]["prompt_tokens"], rows[-1]["instruction_kept"], rows[-1]["needle_found"])
    unload("qwen2.5:1.5b")
    warm("qwen2.5:1.5b")
    # Does Ollama load a model before refusing a prompt that does not fit? Time the refusal cold and warm.
    big = next(p for p in overflow_prompts() if p["records"] == 160)
    refusals = []
    for state in ("cold", "warm", "cold", "warm"):
        if state == "cold":
            unload("qwen3:8b")
        else:
            warm("qwen3:8b")
        t = time.monotonic()
        r = direct("qwen3:8b", big["messages"], max_tokens=64, truncate=False)
        refusals.append({"state": state, "status": r["status"], "secs": time.monotonic() - t,
                         "loaded_after": [m["name"] for m in loaded()], "error": str(r.get("error") or "")[:160]})
        print("refusal", refusals[-1])
    save("overflow_control", {"instruction": INSTRUCTION, "model": "qwen2.5:1.5b", "num_ctx": 16384, "rows": rows,
                              "refusals_qwen3_8b": refusals})


EXPS = {"overflow_control": exp_overflow_control, "calibrate": exp_calibrate, "overhead": exp_overhead, "burst": exp_burst, "burst32": exp_burst32,
        "overflow": exp_overflow, "estimator": exp_estimator, "breaker": exp_breaker, "ratelimit": exp_ratelimit,
        "think": exp_think}

if __name__ == "__main__":
    names = sys.argv[1:] or ["calibrate"]
    if names == ["all"]:
        names = ["calibrate", "overhead", "burst", "breaker", "ratelimit", "think", "overflow", "estimator", "burst32"]
    for name in names:
        print("==", name, time.strftime("%H:%M:%S"))
        EXPS[name]()
