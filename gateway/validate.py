"""Check an OpenAI style chat request and turn it into what the router needs.

The rule: a parameter the gateway cannot honour is refused with a 400 that names it, never ignored. A client that
sends n=2 or a tools list and gets a normal looking answer would draw the wrong conclusions from it. Only fields
with no effect on the output (user, metadata, store, ...) and unknown names are ignored.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass

from .config import Config
from .upstream import GenParams

MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}")
# developer is OpenAI's newer name for system. Ollama drops a developer message without a word (measured: the
# prompt had the same token count as with no system message), so it is sent as system.
ROLES = {"system": "system", "developer": "system", "user": "user", "assistant": "assistant"}
REASONING_EFFORT = {"none": False, "minimal": False, "low": True, "medium": True, "high": True, "xhigh": True}
SEED_MAX = 2**31 - 1
DEADLINE_MAX_MS = 86_400_000
# Deeper bodies are refused. Real requests are a few levels deep, and OpenAI caps a JSON schema at 10 levels.
MAX_DEPTH = 64


class BadRequest(Exception):
    def __init__(self, message: str, param: str | None = None, code: str = "invalid_value"):
        super().__init__(message)
        self.param = param
        self.code = code


@dataclass
class ChatRequest:
    model: str  # "auto" or a model name
    messages: list[dict]  # exactly {"role", "content"} each, content a string
    params: GenParams
    deadline_s: float | None
    reasoning_effort: str | None

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.messages, sort_keys=True).encode()).hexdigest()

    def log_params(self) -> dict:
        p = self.params
        fmt = None if p.format is None else "json" if p.format == "json" else "schema"
        return {"max_tokens": p.max_tokens, "temperature": p.temperature, "top_p": p.top_p, "top_k": p.top_k,
                "seed": p.seed, "stop": list(p.stop) if p.stop else None, "format": fmt, "think": p.think,
                "reasoning_effort": self.reasoning_effort,
                "deadline_ms": int(self.deadline_s * 1000) if self.deadline_s else None}


def _finite(body: dict) -> None:
    """Python's JSON parser accepts NaN and Infinity, and 1e400 parses as inf. None of them can be sent on.

    The walk uses its own stack, not recursion, and stops at MAX_DEPTH. json.loads accepts nesting thousands of
    levels deep (a 10 KB body is enough), and a recursive walk would then crash with RecursionError, a 500."""
    stack: list[tuple[object, str, int]] = [(body, "", 0)]
    while stack:
        value, path, depth = stack.pop()
        if isinstance(value, float) and not math.isfinite(value):
            raise BadRequest(f"{path} is not a finite number", path.split(".")[0].split("[")[0] or None)
        if isinstance(value, (dict, list)):
            if depth >= MAX_DEPTH:
                raise BadRequest(f"the body is nested more than {MAX_DEPTH} levels deep", code="invalid_json")
            if isinstance(value, dict):
                items = [(v, f"{path}.{k}" if path else str(k)) for k, v in value.items()]
            else:
                items = [(v, f"{path}[{i}]") for i, v in enumerate(value)]
            stack.extend((v, p, depth + 1) for v, p in reversed(items))


def parse_body(raw: bytes) -> dict:
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError) as e:
        raise BadRequest("the body is not valid JSON", code="invalid_json") from e
    if not isinstance(body, dict):
        raise BadRequest("the body must be a JSON object", code="invalid_json")
    _finite(body)
    return body


def _present(body: dict, key: str) -> bool:
    """null means absent, for every field."""
    return body.get(key) is not None


def _int(body: dict, key: str, lo: int, hi: int) -> int | None:
    v = body.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise BadRequest(f"{key} must be an integer from {lo} to {hi}", key)
    return v


def _number(body: dict, key: str, lo: float, hi: float) -> float | None:
    v = body.get(key)
    if v is None:
        return None
    # bool is an int in Python, so it is checked first. The range check also rejects NaN.
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
        raise BadRequest(f"{key} must be a number from {lo:g} to {hi:g}", key)
    return float(v)


def _model(body: dict) -> str:
    model = body.get("model")
    if model is None or model == "auto":
        return "auto"
    if isinstance(model, str) and MODEL_NAME.fullmatch(model):
        return model
    raise BadRequest("model must be \"auto\" or a model name (letters, digits and . _ : / -)", "model")


def _messages(body: dict) -> list[dict]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages must be a non-empty list of objects", "messages")
    out = []
    for i, m in enumerate(messages):
        where = f"messages[{i}]"
        if not isinstance(m, dict):
            raise BadRequest(f"{where} must be an object", "messages")
        role = m.get("role")
        if role in ("tool", "function") or m.get("tool_calls") or m.get("function_call"):
            raise BadRequest(f"{where}: tool calling is not supported", "messages", "unsupported")
        if role not in ROLES:
            raise BadRequest(f"{where}.role must be system, developer, user or assistant", "messages")
        if m.get("images"):
            raise BadRequest(f"{where}: images are not supported", "messages", "unsupported")
        content = m.get("content")
        if isinstance(content, list):
            parts = []
            for j, part in enumerate(content):
                if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                    raise BadRequest(f"{where}.content[{j}]: only text parts are supported", "messages",
                                     "unsupported")
                parts.append(part["text"])
            content = "\n".join(parts)
        elif not isinstance(content, str):
            raise BadRequest(f"{where}.content must be a string or a list of text parts", "messages")
        # Only role and content go to Ollama. Other keys (name, thinking, ...) would reach its native API as is.
        out.append({"role": ROLES[role], "content": content})
    return out


def _stop(body: dict) -> tuple[str, ...] | None:
    stop = body.get("stop")
    if stop is None or stop == []:
        return None
    if isinstance(stop, str):
        stop = [stop]
    # An empty stop string makes the model stop at its first token and return "" as a normal answer.
    if not isinstance(stop, list) or len(stop) > 4 or not all(isinstance(s, str) and s for s in stop):
        raise BadRequest("stop must be a non-empty string or a list of 1 to 4 non-empty strings", "stop")
    return tuple(stop)


def _format(body: dict) -> str | dict | None:
    rf = body.get("response_format")
    if rf is None:
        return None
    kind = rf.get("type") if isinstance(rf, dict) else None
    if kind == "text":
        return None
    if kind == "json_object":
        return "json"
    if kind == "json_schema":
        js = rf.get("json_schema")
        if isinstance(js, dict) and isinstance(js.get("schema"), dict):
            return js["schema"]
        raise BadRequest("response_format json_schema needs json_schema.schema, a JSON schema object",
                         "response_format")
    raise BadRequest("response_format type must be text, json_object or json_schema", "response_format")


def _refuse_unsupported(body: dict) -> None:
    """Known OpenAI parameters that would change the output and that the gateway cannot honour."""
    stream = body.get("stream")
    if stream is not None and not isinstance(stream, bool):
        raise BadRequest("stream must be true or false", "stream")
    if stream:
        raise BadRequest("streaming is not supported", "stream", "unsupported")
    n = body.get("n")
    if n is not None and (isinstance(n, bool) or n != 1):
        raise BadRequest("n must be 1: one choice per request", "n", "unsupported")
    for key in ("tools", "functions"):
        if body.get(key) not in (None, []):
            raise BadRequest(f"{key}: tool calling is not supported", key, "unsupported")
    for key in ("tool_choice", "function_call"):
        if body.get(key) not in (None, "none", "auto"):
            raise BadRequest(f"{key}: tool calling is not supported", key, "unsupported")
    logprobs = body.get("logprobs")
    if logprobs is not None and not isinstance(logprobs, bool):
        raise BadRequest("logprobs must be true or false", "logprobs")
    if logprobs:
        raise BadRequest("logprobs are not supported", "logprobs", "unsupported")
    if _present(body, "top_logprobs"):
        raise BadRequest("top_logprobs is not supported", "top_logprobs", "unsupported")
    if body.get("logit_bias") not in (None, {}):
        raise BadRequest("logit_bias is not supported", "logit_bias", "unsupported")
    for key in ("presence_penalty", "frequency_penalty"):
        v = _number(body, key, -2.0, 2.0)
        if v not in (None, 0.0):
            raise BadRequest(f"{key} is not supported (only 0)", key, "unsupported")
    if body.get("modalities") not in (None, ["text"]):
        raise BadRequest("only the text modality is supported", "modalities", "unsupported")
    for key in ("audio", "prediction"):
        if _present(body, key):
            raise BadRequest(f"{key} is not supported", key, "unsupported")


def _think(body: dict, cfg: Config) -> tuple[bool | None, str | None]:
    think = body.get("think")
    if think is not None and not isinstance(think, bool):
        raise BadRequest("think must be true or false", "think")
    effort = body.get("reasoning_effort")
    if effort is not None and effort not in REASONING_EFFORT:
        raise BadRequest("reasoning_effort must be none, minimal, low, medium, high or xhigh", "reasoning_effort")
    if think is None and effort is not None:
        think = REASONING_EFFORT[effort]
    if think is None:
        think = cfg.default_think
    return think, effort


def _deadline(headers) -> float | None:
    raw = headers.get("X-Deadline-Ms")
    if raw is None or raw == "":
        return None
    if not (raw.isascii() and raw.isdigit()) or not 0 < int(raw) <= DEADLINE_MAX_MS:
        raise BadRequest(f"X-Deadline-Ms must be a whole number of milliseconds from 1 to {DEADLINE_MAX_MS}",
                         "X-Deadline-Ms")
    return int(raw) / 1000


def parse_chat(body: dict, headers, cfg: Config) -> ChatRequest:
    model = _model(body)
    messages = _messages(body)
    _refuse_unsupported(body)
    cap = cfg.max_tokens_cap
    mt = _int(body, "max_tokens", 1, cap)
    mct = _int(body, "max_completion_tokens", 1, cap)
    if mt is not None and mct is not None and mt != mct:
        raise BadRequest("max_tokens and max_completion_tokens disagree; send one", "max_completion_tokens")
    think, effort = _think(body, cfg)
    params = GenParams(
        max_tokens=mct or mt or cfg.default_max_tokens,
        temperature=_number(body, "temperature", 0.0, 2.0),
        top_p=_number(body, "top_p", 0.0, 1.0),
        top_k=_int(body, "top_k", 1, 1000),
        seed=_int(body, "seed", 0, SEED_MAX),
        stop=_stop(body),
        format=_format(body),
        think=think,
    )
    return ChatRequest(model, messages, params, _deadline(headers), effort)
