"""Send N requests at once through the gateway and print which model answered each, and how.

uv run python scripts/smoke.py --n 6 --max-tokens 400
uv run python scripts/smoke.py --n 8 --deadline-ms 20000 --think true
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import requests


def one(url: str, i: int, args) -> dict:
    body = {"model": args.model, "seed": i, "temperature": 0, "max_tokens": args.max_tokens,
            "messages": [{"role": "user", "content": f"In one sentence, what is a token bucket? (request {i})"}]}
    if args.think != "default":
        body["think"] = args.think == "true"
    headers = {"X-Client-Id": "smoke", "X-Experiment": "smoke", "X-Prompt-Id": "smoke", "X-Prompt-Version": "1"}
    if args.deadline_ms:
        headers["X-Deadline-Ms"] = str(args.deadline_ms)
    t = time.perf_counter()
    try:
        r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=600, headers=headers)
    except requests.RequestException as e:
        return {"i": i, "status": None, "error": e.__class__.__name__, "secs": round(time.perf_counter() - t, 1)}
    out = {"i": i, "status": r.status_code, "secs": round(time.perf_counter() - t, 1)}
    try:
        data = r.json()
    except ValueError:
        return {**out, "body": r.text[:100]}  # never raise inside pool.map: the other results would be lost
    g = data.get("gateway") or {}
    out["served"] = g.get("served_model")
    out["attempts"] = [f"{a['model']}:{a['outcome']}" for a in g.get("attempts", [])]
    if r.status_code == 200:
        out["answer"] = data["choices"][0]["message"]["content"][:90]
    else:
        out["error"] = (data.get("error") or {}).get("type")
        out["retry_after"] = r.headers.get("Retry-After")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--deadline-ms", type=int, default=0, help="send X-Deadline-Ms (0: no deadline)")
    ap.add_argument("--think", choices=["true", "false", "default"], default="false",
                    help="qwen3 thinks by default, which costs tokens before the answer")
    a = ap.parse_args()
    with ThreadPoolExecutor(a.n) as pool:
        for res in pool.map(lambda i: one(a.url, i, a), range(a.n)):
            print(json.dumps(res, ensure_ascii=False))
