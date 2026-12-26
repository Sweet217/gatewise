# gatewise

A small LLM gateway for local models. Every LLM call goes through one proxy that:

* spends a **Redis token bucket** per model (estimated prompt tokens plus `max_tokens`, corrected with the real counts after the call) and a request bucket per client,
* walks a **fallback chain** (`qwen3:32b`, then `qwen3:8b`, then `qwen2.5:1.5b` by default) when a model is rate limited, failing, too slow for the request's deadline, or has its circuit breaker open,
* exports **Prometheus** metrics, with a provisioned **Grafana** dashboard,
* writes **one JSON line per call** (which model answered, every attempt and why it failed, tokens, latency, and the prompt id and version) so prompt experiments can be analysed from the raw record.

The backend is Flask, the models run on Ollama, and Redis, Prometheus and Grafana run in Docker.

This is the base for a research project on automating prompt edits (deciding what to change in a prompt to get better results). The gateway is where every call of those experiments is metered and logged.

## Run it

```bash
ollama serve                                   # Ollama on the host, so it can use the Mac's GPU
docker compose -f ops/docker-compose.yml up -d # Redis :6379, Prometheus :9090, Grafana :3000
uv sync
uv run python -m gateway                       # the gateway on :8000
```

Then:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "auto", "think": false, "max_tokens": 200, "messages": [{"role": "user", "content": "Hi"}]}'
```

Grafana opens on the gateway dashboard at http://localhost:3000 (anonymous viewer). `uv run python scripts/smoke.py --n 8 --max-tokens 300` sends a burst of parallel requests; with a small `qwen3:32b` bucket some of them fall back.

## API

`POST /v1/chat/completions` takes the OpenAI chat format (`model`, `messages`, `max_tokens`, `temperature`, `seed`), plus `think` (Qwen3's reasoning switch). Streaming is not supported yet.

* `model: "auto"` starts at the top of the chain. A model in the chain starts there and can only fall back to the models below it. A model outside the chain gets no fallback.
* The answer has a `gateway` object: `call_id`, `served_model`, `fallback`, and `attempts`, a list of `{model, outcome, latency_ms, detail}` where outcome is `ok`, `rate_limited`, `circuit_open`, `timeout`, `error` or `deadline`.
* Status codes: 429 with `Retry-After` when every model is out of capacity (or the client is over its limit), 413 when the call is bigger than every model's whole bucket, 504 when the deadline or the timeouts ran out, 502 when the models answered with errors.

Optional headers: `X-Client-Id` (whose bucket is spent), `X-Deadline-Ms` (the most time the whole request may take, fallbacks included), `X-Prompt-Id`, `X-Prompt-Version` and `X-Experiment` (written to the call log).

`GET /metrics` is the Prometheus endpoint and `GET /healthz` checks Redis and Ollama.

## Settings

All environment variables, read in [gateway/config.py](gateway/config.py):

| Variable | Default | Meaning |
|---|---|---|
| `GATEWISE_CHAIN` | `qwen3:32b,qwen3:8b,qwen2.5:1.5b` | fallback order, strongest first |
| `GATEWISE_MODEL_BUCKETS` | 20,000 tokens, 400/s each | `{"qwen3:32b": [capacity, refill_per_second]}` |
| `GATEWISE_CLIENT_BUCKET` | `60,1` | requests per client: capacity, refill per second |
| `GATEWISE_TIMEOUTS` | 120 s each | per model attempt timeout, `{"qwen3:32b": 300}` |
| `GATEWISE_NUM_CTX` | 4096 each | context window per model |
| `GATEWISE_CALL_LOG` | `logs/calls.jsonl` | where the per-call lines go |
| `GATEWISE_LOG_BODIES` | off | `1` keeps prompts and answers in the call log |

## Metrics

| Metric | Labels |
|---|---|
| `gatewise_requests_total` | `served_model`, `outcome` (`ok`, `fallback`, `capacity`, `deadline`, `upstream_error`, `client_limited`, `too_large`) |
| `gatewise_attempts_total` | `model`, `outcome` |
| `gatewise_fallbacks_total` | `from_model`, `to_model`, `reason` |
| `gatewise_request_seconds`, `gatewise_upstream_seconds` | histograms |
| `gatewise_tokens_total` | `model`, `kind` (`prompt`, `completion`) |
| `gatewise_bucket_tokens` | `model` |
| `gatewise_breaker_opened_total`, `gatewise_client_rejected_total` | |

## Measured on an M1 Max with 32 GB

One request at a time, 200 token answers, warm model, through the gateway:

| Model | Tokens per second, whole call |
|---|---|
| qwen3:32b | about 10 |
| qwen3:8b | about 40 |
| qwen2.5:1.5b | about 120 |

Ollama's default context here is 32k tokens. At that size the qwen3:32b KV cache is 8 GB, only 58 of its 65 layers fit on the GPU, and loading it pushes the other models out of memory. In a burst of 6 parallel requests that made qwen3:32b time out at 120 s and fall back. With `num_ctx` at 4096 it stays fully on the GPU at 21 GB. Ollama also runs one request per model at a time, so in a burst the later requests wait in its queue: 6 parallel requests to qwen3:32b took from 18 to 53 s each.

## Tests

```bash
uv run pytest
```

The tests start a real `redis-server` on a free port and use a scripted fake in place of Ollama, so every fallback path can be forced: an empty bucket, an error, a timeout, an open breaker, a deadline, a client limit, and a call too big for any bucket.
