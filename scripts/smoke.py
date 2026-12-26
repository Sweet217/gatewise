"""Send N requests at once through the gateway and print which model answered each, and how.

uv run python scripts/smoke.py --n 6 --max-tokens 400
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import requests


def one(url: str, i: int, max_tokens: int, model: str) -> dict:
    body = {"model": model, "think": False, "seed": i, "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": f"In one sentence, what is a token bucket? (request {i})"}]}
    t = time.perf_counter()
    r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=600,
                      headers={"X-Client-Id": "smoke", "X-Experiment": "smoke", "X-Prompt-Id": "smoke", "X-Prompt-Version": "1"})
    data = r.json()
    g = data.get("gateway", {})
    return {"i": i, "status": r.status_code, "served": g.get("served_model"), "secs": round(time.perf_counter() - t, 1),
            "attempts": [f"{a['model']}:{a['outcome']}" for a in g.get("attempts", [])],
            "answer": (data.get("choices") or [{}])[0].get("message", {}).get("content", "")[:90]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--model", default="auto")
    a = ap.parse_args()
    with ThreadPoolExecutor(a.n) as pool:
        for res in pool.map(lambda i: one(a.url, i, a.max_tokens, a.model), range(a.n)):
            print(json.dumps(res, ensure_ascii=False))
