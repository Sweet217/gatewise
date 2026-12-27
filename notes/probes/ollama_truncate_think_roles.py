"""Probes for README findings 3, 4 and 6 that had no raw record: truncate false, format with thinking, the
developer role, and an empty stop string. Small models only (qwen2.5:1.5b and qwen3:8b), and num_ctx 4096 on every
call, the gateway's setting, so Ollama does not reload a model with another context size.

uv run python notes/probes/ollama_truncate_think_roles.py
"""

import time

import requests

U = "http://127.0.0.1:11434"
SMALL, MID = "qwen2.5:1.5b", "qwen3:8b"


def chat(body, timeout=120):
    body = {"stream": False, **body, "options": {"num_ctx": 4096, **body.get("options", {})}}
    t = time.perf_counter()
    r = requests.post(f"{U}/api/chat", json=body, timeout=timeout)
    took = round(time.perf_counter() - t, 2)
    try:
        d = r.json()
    except ValueError:
        d = {"raw": r.text[:300]}
    return r.status_code, d, took


def short(d):
    m = d.get("message") or {}
    return {"content": (m.get("content") or "")[:80], "thinking_chars": len(m.get("thinking") or ""),
            "pe": d.get("prompt_eval_count"), "ec": d.get("eval_count"), "done": d.get("done_reason"),
            "eval_s": round((d.get("eval_duration") or 0) / 1e9, 2),
            "total_s": round((d.get("total_duration") or 0) / 1e9, 2), "err": d.get("error")}


# 0. Load both models first, so the timings below do not include a cold load. A load is a chat with no messages.
for model in (SMALL, MID):
    s, d, t = chat({"model": model, "messages": []}, timeout=300)
    print(f"0 load {model}:", s, t, "s", {k: d.get(k) for k in ("done_reason", "load_duration")})

# 1. truncate false: a prompt longer than num_ctx is refused with the exact count, not cut. Digits are about one
# token each, so 9,000 of them are far past 4096.
digits = "0123456789" * 900
for i in range(3):
    s, d, t = chat({"model": SMALL, "truncate": False, "options": {"num_predict": 5},
                    "messages": [{"role": "system", "content": "The secret word is PLUM."},
                                 {"role": "user", "content": digits + "\nWhat is the secret word?"}]})
    print(f"1 truncate false, run {i + 1}:", s, t, "s", str(d.get("error"))[:300])

# 2. format with thinking: does eval_count still count the thinking tokens?
q = [{"role": "user", "content": "What is 2+3? Reply as JSON with the key answer."}]
for name, extra in (("think, format json", {"format": "json"}), ("think, no format", {})):
    s, d, t = chat({"model": MID, "think": True, "messages": q, "options": {"num_predict": 400}, **extra})
    print(f"2 {name}:", s, t, "s", short(d))

# 3. The developer role. If Ollama drops it, the model does not follow it, and the prompt has the same size as with
# no system message at all. A system call runs before each compared call, so the prompt cache helps both the same.
rule = "Answer every question with exactly the word PINEAPPLE."
cases = (("system (resets the cache)", [{"role": "system", "content": rule}]),
         ("developer", [{"role": "developer", "content": rule}]),
         ("system (resets the cache)", [{"role": "system", "content": rule}]),
         ("no system message", []))
for name, first in cases:
    s, d, t = chat({"model": SMALL, "messages": first + [{"role": "user", "content": "What is 2+3?"}],
                    "options": {"num_predict": 10, "temperature": 0}})
    print(f"3 {name}:", s, t, "s", short(d))

# 4. An empty stop string.
for name, stop in (("stop [\"\"]", [""]), ("no stop", None)):
    opts = {"num_predict": 20, "temperature": 0, **({"stop": stop} if stop is not None else {})}
    s, d, t = chat({"model": SMALL, "messages": [{"role": "user", "content": "Say hello in five words."}],
                    "options": opts})
    print(f"4 {name}:", s, t, "s", short(d))
