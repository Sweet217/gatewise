"""Which HTTP status a request gets when no model answered. One ordered rule list, because a request often ends
with a mix of outcomes (one model too long, one busy, one with its breaker open) and every mix needs one answer.

Attempt outcomes fall into five groups:
  stop       bad_request, deadline: the chain ended here
  failed     timeout, error: a model was called and did not answer
  temporary  rate_limited (with a wait), busy, cold, circuit_open: retrying later can work
  too_slow   the model is free, but a call like this takes longer than the time the request has
  permanent  too_long, rate_limited with wait -1 (bigger than the whole bucket), not_found, unsupported

The rules, first match wins:
  1. any bad_request: 400 (Ollama refused the request itself)
  2. any deadline: 504, with x-should-retry false (a retry gets a fresh deadline and adds load)
  3. any timeout: 504;  any error: 502
  4. a model outside the chain that is not pulled: 404 model_not_found
  5. any temporary refusal: 503 models_unavailable if they are all open breakers, else 429.
     Retry-After is the smallest wait among the temporary ones, at least 1 s.
  6. any too_slow: 504, with x-should-retry false. A 429 would be a promise that waiting helps, and a retry with
     the same deadline is refused the same way. A longer deadline or a smaller max_tokens can help.
  7. only permanent refusals: 400 context_length_exceeded if any was too long, else 413 too_large if the call is
     bigger than a bucket, else 400 for an unsupported feature, else 502 model_unavailable (no chain model is pulled:
     a gateway setup problem, not the client's).
"""

from __future__ import annotations

from dataclasses import dataclass, field

TEMPORARY = ("busy", "cold", "circuit_open")


@dataclass
class Verdict:
    status: int
    outcome: str  # the request outcome label in gatewise_requests_total
    type: str
    code: str
    message: str
    param: str | None = None
    retry_after_ms: int | None = None
    extra: dict = field(default_factory=dict)

    @property
    def headers(self) -> dict:
        h = {}
        if self.retry_after_ms is not None:
            h["Retry-After"] = str(max(1, -(-self.retry_after_ms // 1000)))
            h["retry-after-ms"] = str(max(1000, self.retry_after_ms))
        if self.outcome in ("deadline", "too_slow"):
            h["x-should-retry"] = "false"
        return h


def _temporary(a) -> bool:
    return a.outcome in TEMPORARY or (a.outcome == "rate_limited" and a.retry_after_ms != -1)


def _overflow(attempts, max_tokens: int) -> Verdict:
    rows = [a for a in attempts if a.outcome == "too_long"]
    exact = [a.prompt_tokens for a in rows if a.exact and a.prompt_tokens]
    guessed = [a.prompt_tokens for a in rows if a.prompt_tokens]
    prompt = max(exact) if exact else max(guessed) if guessed else None
    biggest = max((a.num_ctx or 0) for a in rows)
    need = f"{prompt + max_tokens} tokens ({prompt} in the messages{'' if exact else ', estimated'}, " \
           f"{max_tokens} for the completion)" if prompt else "more tokens than that"
    return Verdict(400, "context_overflow", "invalid_request_error", "context_length_exceeded",
                   f"This model's maximum context length is {biggest} tokens. However, the request needs {need}.",
                   param="messages",
                   extra={"context": {"max_tokens": max_tokens, "prompt_tokens": prompt, "exact": bool(exact),
                                      "models": [{"model": a.model, "num_ctx": a.num_ctx,
                                                  "prompt_tokens": a.prompt_tokens, "exact": a.exact}
                                                 for a in rows]}})


def classify(attempts: list, *, outside_chain: bool, max_tokens: int) -> Verdict:
    outcomes = {a.outcome for a in attempts}
    if "bad_request" in outcomes:
        a = next(a for a in attempts if a.outcome == "bad_request")
        return Verdict(400, "bad_request", "invalid_request_error", "upstream_rejected",
                       f"the model refused the request: {a.detail}")
    if "deadline" in outcomes:
        return Verdict(504, "deadline", "deadline", "deadline_exceeded",
                       "the request's deadline (X-Deadline-Ms) ran out before a model answered")
    if "timeout" in outcomes:
        return Verdict(504, "timeout", "timeout", "upstream_timeout", "no model answered within its timeout")
    if "error" in outcomes:
        return Verdict(502, "upstream_error", "upstream_error", "upstream_error", "the models answered with errors")
    if outside_chain and "not_found" in outcomes:
        return Verdict(404, "model_not_found", "invalid_request_error", "model_not_found",
                       f"the model {attempts[0].model} does not exist", param="model")
    temporary = [a for a in attempts if _temporary(a)]
    if temporary:
        wait = min((a.retry_after_ms for a in temporary if a.retry_after_ms > 0), default=1000)
        if all(a.outcome == "circuit_open" for a in temporary):
            return Verdict(503, "models_unavailable", "models_unavailable", "models_unavailable",
                           "every model that could take this request has its circuit breaker open",
                           retry_after_ms=wait)
        return Verdict(429, "capacity", "rate_limit", "rate_limit_exceeded",
                       "every model that could take this request is busy or out of capacity", retry_after_ms=wait)
    if "too_slow" in outcomes:
        return Verdict(504, "too_slow", "deadline", "deadline_exceeded",
                       "no model can finish this request in the time it has (its X-Deadline-Ms, or the model's own "
                       "timeout); a longer deadline or a smaller max_tokens would help")
    if "too_long" in outcomes:
        return _overflow(attempts, max_tokens)
    if "rate_limited" in outcomes:
        return Verdict(413, "too_large", "too_large", "request_too_large",
                       "the call is bigger than every model's whole token bucket, so waiting cannot help")
    if "unsupported" in outcomes:
        a = next(a for a in attempts if a.outcome == "unsupported")
        return Verdict(400, "bad_request", "invalid_request_error", "unsupported",
                       f"no model in the chain supports this request: {a.detail}")
    if attempts and outcomes == {"not_found"}:
        return Verdict(502, "model_unavailable", "upstream_error", "model_unavailable",
                       "no model in the chain is pulled into Ollama")
    return Verdict(502, "upstream_error", "upstream_error", "upstream_error", "no model in the chain answered")
