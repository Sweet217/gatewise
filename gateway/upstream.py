"""The call to Ollama's native chat API (not its OpenAI shim), so options such as seed and Qwen3's think flag are explicit."""

from __future__ import annotations

import time
from dataclasses import dataclass

import requests


class UpstreamError(Exception):
    """The model answered with an error, or could not be reached."""


class UpstreamTimeout(UpstreamError):
    pass


@dataclass
class Completion:
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    done_reason: str


class Ollama:
    def __init__(self, base_url: str, session: requests.Session | None = None):
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()

    def chat(self, model: str, messages: list[dict], *, max_tokens: int, temperature: float | None,
             seed: int | None, think: bool | None, timeout_s: float, num_ctx: int | None = None) -> Completion:
        options: dict = {"num_predict": max_tokens}
        if num_ctx:
            options["num_ctx"] = num_ctx
        if temperature is not None:
            options["temperature"] = temperature
        if seed is not None:
            options["seed"] = seed
        body: dict = {"model": model, "messages": messages, "stream": False, "options": options}
        if think is not None:
            body["think"] = think
        start = time.perf_counter()
        try:
            resp = self.session.post(f"{self.base_url}/api/chat", json=body, timeout=timeout_s)
        except requests.Timeout as e:
            raise UpstreamTimeout(f"{model}: no answer in {timeout_s:.0f} s") from e
        except requests.RequestException as e:
            raise UpstreamError(f"{model}: {e.__class__.__name__}") from e
        latency = time.perf_counter() - start
        if resp.status_code != 200:
            raise UpstreamError(f"{model}: HTTP {resp.status_code} {resp.text[:200]}")
        data = resp.json()
        return Completion(
            content=(data.get("message") or {}).get("content", ""),
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            latency_s=latency,
            done_reason=data.get("done_reason") or "",
        )
