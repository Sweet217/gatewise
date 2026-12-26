"""Prometheus metrics. Labels stay low in cardinality: models and outcomes, never prompts or client ids."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120, 240)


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
        self.latency = Histogram("gatewise_request_seconds", "Whole request time, fallbacks included",
                                 ["served_model"], buckets=LATENCY_BUCKETS, registry=r)
        self.upstream_latency = Histogram("gatewise_upstream_seconds", "One model call",
                                          ["model"], buckets=LATENCY_BUCKETS, registry=r)
        self.tokens = Counter("gatewise_tokens_total", "Tokens counted by the model", ["model", "kind"], registry=r)
        self.bucket_tokens = Gauge("gatewise_bucket_tokens", "Tokens left in a model's bucket after the last check",
                                   ["model"], registry=r)
        self.breaker_open = Counter("gatewise_breaker_opened_total", "Times a model's circuit breaker opened",
                                    ["model"], registry=r)
