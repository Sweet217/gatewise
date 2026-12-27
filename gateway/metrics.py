"""Prometheus metrics. Labels stay low in cardinality: models of the chain (anything else is "other"), outcomes and
fixed operation names, never prompts or client ids.

Nothing here reads Redis at scrape time, so /metrics keeps working when Redis is down. Gauges show the value at the
last operation that touched them, except gatewise_inflight, which counts this process's own calls (sum it across
processes): a value copied from Redis by each process goes stale as soon as another process changes it.
"""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, disable_created_metrics

# Nothing reads the <name>_created series, and each one doubles the number of stored series.
disable_created_metrics()

# The top bucket must cover the longest request: the sum of the chain's timeouts (3 x 120 s by default).
LATENCY_BUCKETS = (0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 90, 120, 180, 240, 300, 450, 600)

ATTEMPT_OUTCOMES = ("ok", "rate_limited", "circuit_open", "busy", "cold", "too_slow", "too_long", "timeout", "error",
                    "deadline", "not_found", "unsupported", "bad_request")
# Outcomes after which the router moves to the next model (deadline and bad_request end the chain).
FALLBACK_REASONS = ("rate_limited", "circuit_open", "busy", "cold", "too_slow", "too_long", "timeout", "error",
                    "not_found", "unsupported")
# Request outcomes when no model's answer reached the client (served_model="none").
REFUSED_OUTCOMES = ("capacity", "deadline", "too_slow", "timeout", "upstream_error", "client_limited", "too_large",
                    "body_too_large", "context_overflow", "model_not_found", "model_unavailable", "models_unavailable",
                    "bad_request", "invalid_request", "gateway_unavailable", "internal_error", "client_gone")
# Every outcome the router records a model call's time under (Router._failed and Router._succeeded). The last five
# are refusals: busy is Ollama's HTTP 503, the others its 4xx answers (bad_request also covers a request the
# gateway could not encode).
UPSTREAM_OUTCOMES = ("ok", "timeout", "error", "deadline", "too_long", "busy", "not_found", "unsupported",
                     "bad_request")
REDIS_OPS = ("client_bucket", "admit", "breaker", "refund", "debt", "ewma", "lease_release")


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None):
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.requests = Counter("gatewise_requests_total", "Requests by the model that served them and the outcome",
                                ["served_model", "outcome"], registry=r)
        self.attempts = Counter("gatewise_attempts_total", "Attempts per model and outcome",
                                ["model", "outcome"], registry=r)
        self.fallbacks = Counter("gatewise_fallbacks_total", "Moves down the chain",
                                 ["from_model", "to_model", "reason"], registry=r)
        self.client_rejected = Counter("gatewise_client_rejected_total", "Requests refused by a client's bucket",
                                       registry=r)
        self.latency = Histogram("gatewise_request_seconds", "Whole request time, fallbacks included; "
                                 "served_model none is requests that reached the router and got no answer from any "
                                 "model (a client that hung up, 499, and a Redis failure, 503, are not timed)",
                                 ["served_model"], buckets=LATENCY_BUCKETS, registry=r)
        self.upstream_latency = Histogram("gatewise_upstream_seconds", "One model call, by how it ended",
                                          ["model", "outcome"], buckets=LATENCY_BUCKETS, registry=r)
        self.tokens = Counter("gatewise_tokens_total", "Tokens counted by the model", ["model", "kind"], registry=r)
        self.bucket_tokens = Gauge("gatewise_bucket_tokens", "Tokens in a model's bucket after the last bucket "
                                   "operation (below 0 is debt)", ["model"], registry=r)
        self.breaker_open = Counter("gatewise_breaker_opened_total", "Times a model's circuit breaker opened",
                                    ["model"], registry=r)
        self.inflight = Gauge("gatewise_inflight", "Calls this gateway process has in flight on a model (sum it "
                              "across processes)", ["model"], registry=r)
        self.cold_loads = Counter("gatewise_cold_loads_total",
                                  "Calls that found the model unloaded (or could not tell) and reported a load "
                                  "over 1 s, or reported a load over 5 s",
                                  ["model"], registry=r)
        self.warmups = Counter("gatewise_warmups_total", "Background loads started for a cold model", ["model"],
                               registry=r)
        self.calllog_errors = Counter("gatewise_calllog_errors_total", "Call log lines that could not be written",
                                      registry=r)
        self.redis_errors = Counter("gatewise_redis_errors_total", "Redis errors, by the operation that hit them",
                                    ["op"], registry=r)

    def prime(self, chain: tuple[str, ...] | list[str]) -> None:
        """Create every expected series at 0: each chain model's, the served_model="none" ones and one per Redis
        operation. A labeled counter that first shows up already at 1 loses that first event in rate() and
        increase(), which undercounts short experiments. Models outside the chain share the label "other", whose
        series appear on first use."""
        for model in chain:
            self.breaker_open.labels(model)
            self.inflight.labels(model)
            self.cold_loads.labels(model)
            self.warmups.labels(model)
            self.latency.labels(model)
            for o in ("ok", "fallback"):
                self.requests.labels(model, o)
            for o in ATTEMPT_OUTCOMES:
                self.attempts.labels(model, o)
            for o in UPSTREAM_OUTCOMES:
                self.upstream_latency.labels(model, o)
            for kind in ("prompt", "completion"):
                self.tokens.labels(model, kind)
        for a, b in zip(chain, chain[1:]):
            for reason in FALLBACK_REASONS:
                self.fallbacks.labels(a, b, reason)
        for o in REFUSED_OUTCOMES:
            self.requests.labels("none", o)
        self.latency.labels("none")
        for op in REDIS_OPS:
            self.redis_errors.labels(op)
