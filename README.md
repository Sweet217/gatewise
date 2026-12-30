# gatewise

A small LLM gateway for local models. Every LLM call goes through one proxy that:

* spends a **Redis token bucket** per model (estimated prompt tokens plus `max_tokens`, corrected with the real counts after the call) and a request bucket per client,
* walks a **fallback chain** (`qwen3:32b`, then `qwen3:8b`, then `qwen2.5:1.5b` by default) when a model is rate limited, busy, too small for the prompt, failing, too slow for the request's deadline, or has its circuit breaker open,
* never lets Ollama **cut a prompt silently**, and says when an answer ran past the context window,
* exports **Prometheus** metrics, with a provisioned **Grafana** dashboard,
* writes **one JSON line per call** (which model answered, every attempt and why it failed, tokens, latency, and the prompt id and version) so prompt experiments can be analyzed from the raw record.

The backend is Flask, the models run on Ollama, and Redis, Prometheus and Grafana run in Docker.

This is the base for a research project on automating prompt edits (deciding what to change in a prompt to get better results). The gateway is where every call of those experiments is metered and logged.

## Run it

```bash
brew services start ollama                     # Ollama on the host (GPU), restarted by launchd
docker compose -f ops/docker-compose.yml up -d # Redis :6379, Prometheus :9090, Grafana :3000
uv sync
uv run python -m gateway                       # the gateway on :8000
```

The Homebrew service runs Ollama with flash attention on and an 8-bit KV cache (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`) and logs to `/opt/homebrew/var/log/ollama.log`. Plain `ollama serve` uses an f16 KV cache instead; the numbers measured before 2026-12-26 21:13 were taken that way.

Then:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "auto", "think": false, "max_tokens": 200, "messages": [{"role": "user", "content": "Hi"}]}'
```

Grafana opens on the gateway dashboard at http://localhost:3000 (anonymous viewer).

`uv run python scripts/smoke.py --n 8 --max-tokens 300` sends a burst of parallel requests. The default buckets (20,000 tokens) hold all 8 calls, so to see bucket fallbacks start the gateway with a small `qwen3:32b` bucket, for example `GATEWISE_MODEL_BUCKETS='{"qwen3:32b": [1000, 5]}'`. Without that, the burst shows busy fallbacks: once the gateway has measured how long a qwen3:32b call takes, it sends only as many calls there as can finish within the timeout, and the rest go down the chain. `--deadline-ms 20000` adds a deadline, and `--think default` lets qwen3 think (which costs tokens before the answer).

To run a second gateway against the same Redis (an experiment next to the live one), give it its own `GATEWISE_KEY_PREFIX` and `GATEWISE_PORT`. Otherwise both spend the same buckets and trip the same breakers. Keep `GATEWISE_SHARED_PREFIX` the same while both use the same Ollama: the in-flight leases, timing averages and warm-up flags describe that Ollama's queues, so each gateway must see the other's calls, or together they would overfill a queue that each one thinks is short. Give it its own `GATEWISE_SHARED_PREFIX` only when it talks to a different Ollama.

## API

### `POST /v1/chat/completions`

The OpenAI chat format. A parameter the gateway cannot honor is refused with a 400 that names it in `error.param`. It is never ignored, because a client that sends `n: 2` and gets one answer back would draw the wrong conclusions.

Supported:

| Field | Rule | Sent to Ollama as |
|---|---|---|
| `model` | `"auto"` (or absent), or a model name: letters, digits and `. _ : / -`, up to 200 characters | the model |
| `messages` | a non-empty list. `role` is `system`, `developer`, `user` or `assistant`. `content` is a string, or a list of `{"type": "text", "text": ...}` parts | each message as exactly `{role, content}`. `developer` becomes `system`. Text parts are joined with a newline |
| `max_tokens` or `max_completion_tokens` | an integer from 1 to `GATEWISE_MAX_TOKENS_CAP` (default 8192). If both are sent they must agree. Default 512 | `options.num_predict` |
| `temperature` | a number from 0 to 2 | `options.temperature` |
| `top_p` | a number from 0 to 1 | `options.top_p` |
| `top_k` | an integer from 1 to 1000 (an extension, not in OpenAI's API) | `options.top_k` |
| `seed` | an integer from 0 to 2^31 - 1 | `options.seed` |
| `stop` | a non-empty string, or a list of 1 to 4 non-empty strings | `options.stop` |
| `response_format` | `{"type": "text"}` (nothing), `{"type": "json_object"}`, or `{"type": "json_schema", "json_schema": {"schema": {...}}}` | `format: "json"` or `format: <schema>` |
| `think` | `true` or `false` (Qwen3's reasoning switch, an extension) | `think` |
| `reasoning_effort` | `none` or `minimal` turn thinking off; `low`, `medium`, `high` or `xhigh` turn it on. An explicit `think` wins | `think` |

`null` means absent for every field. When neither `think` nor `reasoning_effort` is sent, `GATEWISE_DEFAULT_THINK` decides, and when that is unset each model uses its own default (qwen3 thinks).

Refused with a 400: `stream: true`, `n` other than 1, `tools` or `functions` other than an empty list, `tool_choice` or `function_call` other than `none` or `auto`, `tool` or `function` messages, messages with `tool_calls`, `function_call` or `images`, non-text content parts, `logprobs: true`, `top_logprobs`, a non-empty `logit_bias`, a non-zero `presence_penalty` or `frequency_penalty`, `modalities` other than `["text"]`, `audio`, `prediction`, an empty stop string, NaN, Infinity or numbers too large for a float anywhere in the body, and `true`/`false` where a number is expected.

Ignored, because they do not change the output: `user`, `metadata`, `store`, `service_tier`, `stream_options` (with `stream` false), `parallel_tool_calls`, empty `tools`, `functions` and `stop` lists, `tool_choice` or `function_call` set to `none` or `auto`, and any unknown field. The body may be at most `GATEWISE_MAX_BODY_BYTES` (1 MiB).

Which models can be asked for:

* `model: "auto"` starts at the top of the chain. A model in the chain starts there and can only fall back to the models below it.
* A model outside the chain is served only if Ollama lists it (`/api/tags`, cached for 30 s), and it gets no fallback. A name with no tag matches `:latest`. Unknown names get a 404 and touch no bucket, Redis key or metric label, so a client sending random names cannot grow either.

The answer is OpenAI's `chat.completion`. When the model thought, its thinking is in `choices[0].message.reasoning_content`. `finish_reason` is `length` when the model hit `max_tokens`, when it ran past the context window (see below), or when thinking used up `max_tokens` and the answer is empty.

The answer also has a `gateway` object: `call_id`, `requested`, `served_model`, `fallback`, and `attempts`, a list with one entry per model tried: `model`, `outcome`, `latency_ms`, and when they apply `detail`, `retry_after_ms`, `charged` (tokens left charged to the bucket), `inflight` (calls already in flight on that model), `resident` (whether the model was loaded), `load_s`, `queue_s` (time in Ollama's queue), `think_dropped`, `context_shifted`, and for `too_long` the `prompt_tokens`, `num_ctx` and whether the count is `exact`.

Attempt outcomes:

| Outcome | Meaning | Charged | Breaker |
|---|---|---|---|
| `ok` | the model answered | the real token count | reset |
| `too_long` | the prompt plus `max_tokens` cannot fit the model's `num_ctx` (the gateway's estimate, or Ollama's exact count) | no for the gateway's check, refunded for Ollama's exact count | no |
| `circuit_open` | the model's breaker is open | no | |
| `too_slow` | the model is free, but a call like this one takes longer than the time left. Waiting would not help | no | no |
| `cold` | the model is not loaded, and the load would not leave time for the call (or its load time is not measured yet, see below). A background warm-up starts when it is safe | no | no |
| `busy` | the model is at its in-flight cap, or the calls ahead of this one would not leave it time, or Ollama's queue is full (503) | no for the gateway's checks, refunded for Ollama's 503 | no |
| `rate_limited` | the model's bucket cannot cover the estimate | no | no |
| `timeout` | no answer within the model's own timeout | refunded | only if nothing was queued ahead and the model was not known to be unloaded |
| `deadline` | the request's `X-Deadline-Ms` ran out | no when it passed before the call, refunded when it ran out during the call | never |
| `error` | 5xx, connection error, or a reply that is not valid JSON | refunded | yes |
| `not_found` | Ollama does not have the model (404) | refunded | no |
| `unsupported` | the model lacks a feature the request needs (an Ollama "does not support" 400) | refunded | no |
| `bad_request` | Ollama refused the request itself. The chain stops: no other model would take it | refunded | no |

Optional headers: `X-Client-Id` (whose bucket is spent, at most 200 characters), `X-Deadline-Ms` (the most time the whole request may take, fallbacks included, from 1 to 86,400,000), `X-Prompt-Id`, `X-Prompt-Version` and `X-Experiment` (written to the call log).

The deadline counts from when the router starts on the request, after validation, the model lookup and the client bucket (normally a few milliseconds; for a model outside the chain, the lookup can first ask Ollama for its model list). The gateway cannot stop an upstream call that is already running other than by giving up on it, so send an `X-Deadline-Ms` no larger than your own client timeout. If the client hangs up, no further fallback is started for it, and the call log records status 499.

### Status codes

Every error response the gateway sends is JSON in OpenAI's error shape `{"error": {"message", "type", "code", "param"}}`, including 404, 405, 413 and crashes; `/healthz` answers with its own report. A request that waitress itself refuses before the gateway sees it gets waitress's plain-text error, with no call log line and no metric: a body 64 KiB or more over `GATEWISE_MAX_BODY_BYTES` (413), and also malformed HTTP, a transfer encoding other than chunked, or a header block of 262,144 bytes or more (400, 501 or 431). When no model answered, the outcome mix decides the status, first match wins:

| Status | `code` | When |
|---|---|---|
| 200 | | a model answered |
| 400 | `invalid_value`, `invalid_json`, `unsupported` | the request failed validation (request outcome `invalid_request`) |
| 400 | `upstream_rejected` | Ollama refused the request itself (outcome `bad_request`) |
| 504 | `deadline_exceeded` | the request's deadline ran out. Sent with `x-should-retry: false`, because a retry gets a fresh deadline and adds load |
| 504 | `upstream_timeout` | a model timed out and no other answered |
| 502 | `upstream_error` | a model failed with an error and no other answered |
| 404 | `model_not_found` | a model outside the chain that Ollama does not have |
| 503 | `models_unavailable` | the only models that could take the call have open breakers. `Retry-After` is the shortest cooldown left |
| 429 | `rate_limit_exceeded` | the models that could take the call are rate limited, busy or cold. `Retry-After` (and `retry-after-ms`) is the shortest wait among them: a bucket's refill time, a busy model's run time, a cold model's load time, or a breaker's cooldown. At least 1 s |
| 504 | `deadline_exceeded` | the models that could take the call are free, but each needs longer than the time the request has (outcome `too_slow`). Sent with `x-should-retry: false` and no `Retry-After`, because a retry with the same deadline is refused the same way. A longer deadline or a smaller `max_tokens` can help |
| 400 | `context_length_exceeded` | no model's context window fits the prompt plus `max_tokens`. The message names the largest window and the tokens needed, as OpenAI does, and `gateway.context` lists the numbers per model |
| 413 | `request_too_large` | the call is bigger than every model's whole bucket, so waiting cannot help (outcome `too_large`), or the body is less than 64 KiB over `GATEWISE_MAX_BODY_BYTES` (outcome `body_too_large`; a larger body gets waitress's plain-text 413, see above) |
| 400 | `unsupported` | no model in the chain supports the request |
| 502 | `model_unavailable` | no chain model is pulled into Ollama: a gateway setup problem |
| 502 | `upstream_unreachable` | a model outside the chain was asked for, and Ollama has not answered `/api/tags` since the gateway started, so it cannot be checked |
| 429 | `rate_limit_exceeded` | the client is over its request bucket (`client_limited`). This never falls back |
| 503 | `gateway_unavailable` | Redis failed before any model answered. A model that was tried before Redis failed is still listed in `gateway.attempts` and the call log |
| 500 | `internal_error` | a bug |

Redis errors after a model answered never cost the client the answer: the bucket correction, breaker reset, run-time average and lease release are best effort, counted in `gatewise_redis_errors_total`, and noted in the call log. A 503 there would make the OpenAI SDK retry (it retries every 5xx twice by default) and the model would do the work again.

### Other routes

* `GET /v1/models` lists the chain models, then every other model Ollama has, in OpenAI's list shape. If Ollama is down, it lists the chain plus the last model list Ollama gave, or only the chain when Ollama has not answered since the gateway started.
* `GET /metrics` is the Prometheus endpoint. It never reads Redis, so it keeps working when Redis is down.
* `GET /healthz` reports Redis, Ollama, and for each chain model whether it is pulled and whether its breaker is open. It asks Redis and Ollama (`/api/tags`, with a 2 s timeout) on every check, never from a cache, and answers 503 when either does not answer or no chain model is pulled. Open breakers are reported but do not fail it: they heal on their own, and a probe that restarts the gateway on them would make things worse.

## How a model is chosen

For each model in the chain, in order, the gateway checks the following before calling it. Each check is cheap and charges nothing, so a refusal costs the model nothing.

1. **Too long.** Does the prompt plus `max_tokens` fit the model's `num_ctx`? The guard counts 3 characters per token (`GATEWISE_GUARD_CHARS_PER_TOKEN`), plus 32 tokens per request and 6 per message for the chat template. For this project's English, Python and JSON a qwen3 token holds 3.5 to 4.4 characters, so the guard overestimates them on purpose: it skips a hopeless prompt before loading a 20 GB model for it. Dense text holds far fewer (hex digests about 1.1, Base64 about 1.3, short key and value records about 2.1) and beats any fixed ratio, so the guard is not what keeps the promise. Every call sends `truncate: false`, and Ollama then refuses a prompt that does not fit with HTTP 400 and its exact token count, in 0.12 to 0.13 s when the model is loaded ([raw output](notes/results/2026-12-26/ollama-probes-truncate-think-roles.txt)). The gateway records `too_long`, refunds, and uses that exact count to skip later models whose window is also too small, without calling them.
2. **Deadline.** Has the request's deadline already passed?
3. **Breaker.** Is the model's circuit breaker open?
4. **Too slow.** The gateway keeps moving averages (alpha 0.2) of each model's run time (prompt eval plus generation, from Ollama's own durations, without queue wait or load) and of that run time per completion token. This call's own run time is the average run time, or `max_tokens` times the time per token when that is less. The budget is the model's timeout or the time left before the deadline, whichever is shorter. If this call's own run time is longer than the budget, the model is skipped as `too_slow`, even when it is idle: waiting would not help. Scaling by `max_tokens` matters because only calls that run feed the averages. With a plain average, one 2,000-token call that ran 100 s kept every 5-token request with a 30 s deadline away from an idle model, the average never moved again, and the client got a 429 that no retry could clear. Before the first measurement nothing is skipped here.
5. **Cold.** If Ollama says the model is not loaded (`/api/ps`, cached for 2 s), and its measured cold-load time plus this call's own run time is longer than the budget, the model is skipped and one background warm-up starts (guarded across gateway processes by a Redis flag). When the load time is not measured yet and the deadline is shorter than the model's timeout, the same happens, except for the last model of the chain, which is still tried because refusing it would fail the request anyway. Without this, an unknown load could eat the whole deadline and end the request with a 504 while a loaded model further down sat idle. The warm-up is timed, and its time feeds the cold-load average (alpha 0.2), so the check has a number next time. Calls feed it too: a call that found the model unloaded (or could not tell, because `/api/ps` did not answer) and reported a `load_duration` over 1 s, and a call to a model listed as loaded that reported more than 5 s, because then the model was unloaded after the call was admitted (for example by a model of its exclusive group). A call to a model that is already loaded can report just over 1 s (up to 1.48 s in the call logs), and four such samples once pulled qwen3:32b's average from about 15 s to 6.9 s. Any reported load over 1 s also clears the cached loaded-models list. Without the warm-up, traffic with short deadlines would abort every load and the model would never come back. A warm-up unloads the other models of its exclusive group, so it does not start while one of them is loaded, has calls in flight, or is being warmed: that model may be the very fallback this request goes to next, and its busy check cannot see a load. After a timeout on a model that was not loaded, a warm-up starts too, because Ollama aborts a load when the client gives up.
6. **Busy.** Ollama runs one call per model at a time and queues the rest. The gateway keeps a lease per call in flight, per model, in Redis. A lease lasts the attempt's budget plus 30 s, so a crashed gateway's leases expire on their own. The model is skipped when it already has `GATEWISE_MAX_INFLIGHT` calls in flight, or when the calls ahead of this one (calls in flight x average run time) plus this call's own run time are longer than the budget. The rule applies with or without a deadline. At about 50 s per qwen3:32b call and a 120 s timeout it admits 2 calls of average length, and the rest fall back. A short call still fits behind them. Before the first measurement only the cap applies. For a model that is not loaded, its measured cold-load time counts as waiting; for a model in an exclusive group, so do the queues of the other group members (they must unload first).
7. **Rate limited.** Can the model's token bucket cover the estimate (prompt characters / 4 plus `max_tokens`)?

Then the model is called. After the call:

* The bucket is corrected with the real token count. When the real count is higher than the estimate, the difference is charged even below zero. Nothing waits for that debt: until it is repaid, a call the model's bucket cannot cover goes to the next model in the chain, or gets a 429 with `Retry-After` when no model can take it.
* A timeout or a deadline gives the estimate back, like every other failure. Ollama stops generating when the gateway gives up (finding 2), and nothing was delivered. A call that timed out while queued never ran at all. Keeping the charge drained buckets for nothing: in a scratch test with a frozen clock, four requests with a 1 s deadline and `max_tokens` 4000 left the default 20,000-token bucket at 3,960, so 16,040 tokens were charged for nothing, about 40 s of refill at the default 400 per second. The in-flight cap and the busy check are what protect a loaded model, so the bucket does not need to double as one.
* A timeout counts toward the breaker unless calls were queued ahead of it or the model was known not to be loaded. A timeout behind a queue or a cold load says nothing about the model's health. The trade-off: a model that hangs under constant load only counts the timeouts of calls that found it idle, so its breaker may open late. The in-flight cap limits the damage to a few calls per timeout period, and busy fallback moves the rest down the chain.
* If a model refuses `think` ("does not support thinking"), the same attempt retries once without it, without a second charge, and the model is remembered as not able to think. Normally this never happens: the gateway reads each model's capabilities from `/api/show` once, and drops `think` for models that cannot think (`think_dropped` in the attempt).
* If prompt plus answer tokens passed `num_ctx`, Ollama shifted the context during generation and dropped the oldest tokens. The attempt is marked `context_shifted` and `finish_reason` is `length`.

## Settings

Every environment variable the gateway reads ([gateway/config.py](gateway/config.py) and [gateway/__main__.py](gateway/__main__.py)). A bad value stops the gateway at startup with a clear message.

| Variable | Default | Meaning |
|---|---|---|
| `GATEWISE_HOST` | `127.0.0.1` | address the gateway listens on |
| `GATEWISE_PORT` | `8000` | port |
| `GATEWISE_THREADS` | `32` | waitress threads. Every waiting call holds a thread for up to its timeout, so use at least the sum of the chain's in-flight caps plus 8 (models outside the chain add their own default caps). The gateway logs a warning at startup otherwise, because requests would then queue inside waitress, where neither the deadline nor the busy check can see them, and `/metrics` scrapes would time out |
| `GATEWISE_LOG_BODIES` | off | `1` keeps prompts, answers and thinking in the call log |
| `GATEWISE_CALL_LOG` | `logs/calls.jsonl` | where the per-call lines go |
| `GATEWISE_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama |
| `GATEWISE_REDIS_URL` | `redis://127.0.0.1:6379/0` | Redis |
| `GATEWISE_REDIS_TIMEOUT_S` | `0.5` | Redis socket timeout, with no retries. redis-py's default of 5 s would hold every request for 5 s when Redis hangs |
| `GATEWISE_KEY_PREFIX` | `gatewise` | prefix of the Redis keys this gateway owns (buckets and breakers), so a second gateway can share a Redis without sharing quotas |
| `GATEWISE_SHARED_PREFIX` | `gatewise` | prefix of the Redis keys that describe the Ollama instance (in-flight leases, timing averages, warm-up flags). Gateways in front of the same Ollama must use the same value |
| `GATEWISE_CHAIN` | `qwen3:32b,qwen3:8b,qwen2.5:1.5b` | fallback order, strongest first |
| `GATEWISE_MODEL_BUCKETS` | 20,000 tokens, 400/s each | `{"qwen3:32b": [capacity, refill_per_second]}`. Both must be above 0: a fixed quota (no refill) is not supported |
| `GATEWISE_CLIENT_BUCKET` | `60,1` | requests per client: capacity, refill per second |
| `GATEWISE_TIMEOUTS` | 120 s each | per model attempt timeout, `{"qwen3:32b": 300}` |
| `GATEWISE_DEFAULT_TIMEOUT_S` | `120` | attempt timeout for models not in `GATEWISE_TIMEOUTS` |
| `GATEWISE_BREAKER_FAILURES` | `3` | failures that open a model's breaker. A call the model answers clears the count, so they must come with no success between them |
| `GATEWISE_BREAKER_WINDOW_S` | `60` | the window those failures must fall in. It starts at the first failure and does not slide: with the defaults, the breaker opens after 3 failures with no success between them within 60 s of the first |
| `GATEWISE_BREAKER_COOLDOWN_S` | `30` | how long an open breaker skips the model |
| `GATEWISE_DEFAULT_MAX_TOKENS` | `512` | `max_tokens` when the request has none |
| `GATEWISE_MAX_TOKENS_CAP` | `8192` | the most a request may ask for |
| `GATEWISE_NUM_CTX` | 4096 each | context window per model, `{"qwen3:32b": 4096}` |
| `GATEWISE_DEFAULT_NUM_CTX` | `4096` | context window for models not in `GATEWISE_NUM_CTX` |
| `GATEWISE_GUARD_CHARS_PER_TOKEN` | `3.0` | the overflow guard's characters per token. `0` turns the guard off (Ollama's exact check still applies) |
| `GATEWISE_DEFAULT_THINK` | unset | `true` or `false` sets `think` when the request does not. Unset keeps each model's default |
| `GATEWISE_MAX_INFLIGHT` | 4 each | in-flight cap per model, `{"qwen3:32b": 2}`. A ceiling: the busy rule usually admits fewer |
| `GATEWISE_DEFAULT_MAX_INFLIGHT` | `4` | in-flight cap for models not in `GATEWISE_MAX_INFLIGHT` |
| `GATEWISE_EXCLUSIVE` | `[]` | groups of models that cannot be loaded together, `[["qwen3:32b", "qwen3:8b"]]` |
| `GATEWISE_MAX_BODY_BYTES` | `1048576` | the largest request body. A 4096-token prompt is about 18 KB |

The tests read `GATEWISE_TEST_REDIS_SERVER` (default: `redis-server` on the PATH), so the suite can run against the Redis 7.4 the compose file uses. The gateway only uses commands that exist in Redis 7.4.

## Metrics

Labels stay low in cardinality: models outside the chain share the label `other`. Gauges show the value at the last operation that touched them, except `gatewise_inflight`, which each process counts for itself.

| Metric | Labels | Meaning |
|---|---|---|
| `gatewise_requests_total` | `served_model`, `outcome` | `ok` and `fallback` for answered requests. With `served_model="none"`: `capacity`, `models_unavailable`, `deadline`, `too_slow`, `timeout`, `upstream_error`, `model_unavailable`, `client_limited`, `too_large`, `body_too_large`, `context_overflow`, `model_not_found`, `bad_request`, `invalid_request`, `gateway_unavailable`, `internal_error`, `client_gone` |
| `gatewise_attempts_total` | `model`, `outcome` | every attempt, with the outcomes in the table above |
| `gatewise_fallbacks_total` | `from_model`, `to_model`, `reason` | moves down the chain, by the outcome that caused them |
| `gatewise_request_seconds` | `served_model` | histogram of whole requests, fallbacks included. `none` is requests that reached the router and got no answer from any model in the chain (a client that hung up, 499, and a Redis failure, 503, are not timed) |
| `gatewise_upstream_seconds` | `model`, `outcome` | histogram of model calls: `ok`, `timeout`, `deadline`, `error`, and the calls Ollama refused: `busy` (its 503) and `too_long`, `not_found`, `unsupported` and `bad_request` (its 4xx answers) |
| `gatewise_tokens_total` | `model`, `kind` | `prompt` and `completion` tokens as the model counted them |
| `gatewise_bucket_tokens` | `model` | tokens in the bucket after the last bucket operation. Below 0 is debt |
| `gatewise_inflight` | `model` | calls this gateway process has in flight. Each process counts its own calls, so the value is exact and cannot go stale when another process changes the shared count. The dashboard sums the processes |
| `gatewise_breaker_opened_total` | `model` | breaker openings (exactly one per opening, even when many failures land together) |
| `gatewise_cold_loads_total` | `model` | calls that reported a `load_duration` over 1 s after finding their model unloaded (or not being able to tell, because `/api/ps` did not answer), and calls that reported more than 5 s |
| `gatewise_warmups_total` | `model` | background warm-ups started for a cold model |
| `gatewise_client_rejected_total` | | requests refused by a client's bucket |
| `gatewise_redis_errors_total` | `op` | Redis errors by operation: `client_bucket` and `admit` (before a model answered: 503), and `breaker`, `refund`, `debt`, `ewma`, `lease_release` (best effort) |
| `gatewise_calllog_errors_total` | | call log lines that could not be written. The answer is still served |

Every counter and histogram series of the chain models and of `none` exists at 0 from startup, because a counter that first shows up at 1 loses that first event in `rate()` and `increase()`. The `other` series appear with the first call to a model outside the chain. The `_created` series are turned off: nothing reads them, and each one doubles the stored series. Latency buckets go up to 600 s, past the longest possible request (three 120 s timeouts).

The call log has one line per chat request the gateway sees, refusals, crashes and bodies less than 64 KiB over the size limit included (waitress refuses a larger body before the gateway sees it, see the status codes): status, outcome, requested and served model, every attempt, usage (`usage_estimated` when thinking tokens were estimated), `done_reason`, `finish_reason`, the `think` value sent, every output-changing parameter after validation (`max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `format`, `think`, `reasoning_effort`, `deadline_ms`), a sha256 of the normalized messages (a prompt hashes the same whether it was sent as a string or as text parts), and `redis_errors` when a best-effort write failed.

## Measured on an M1 Max with 32 GB

One request at a time, `max_tokens` 200 (answers of 118 to 200 tokens), warm model, through the gateway, measured before the move to the Homebrew service at 2026-12-26 21:13 (Table III of the write-up has the numbers of the benchmark setup):

| Model | Tokens per second, whole call |
|---|---|
| qwen3:32b | about 10 |
| qwen3:8b | about 40 |
| qwen2.5:1.5b | about 120 |

Ollama's default context here is 32k tokens. At that size the qwen3:32b KV cache is 8 GB, only 58 of its 65 layers fit on the GPU, and loading it pushes the other models out of memory. In a burst of 6 parallel requests that made qwen3:32b time out at 120 s and fall back. With `num_ctx` at 4096 it stays fully on the GPU at 21 GB. Ollama also runs one request per model at a time, so in a burst the later requests wait in its queue: 6 parallel requests to qwen3:32b took from 18 to 53 s each.

### What Ollama does, and what the gateway does about it

Measured with Ollama 0.32.1 on the same Mac.

1. **One request per model at a time.** Three parallel qwen3:8b calls finished at 3.2, 6.1 and 8.9 s. The queue wait counts against the gateway's timeout, so a burst of qwen3:32b calls timed out at 120 s and opened the breaker of a healthy model. The gateway now counts calls in flight, sends a model only what it can finish in time, and does not blame a model for a timeout spent in its queue.
2. **Giving up stops the work.** When the client closes the connection, Ollama stops that generation: a short call sent right after abandoning a 700-token generation at 2 s took 0.31 s. So a timed-out call does not keep the model busy.
3. **Silent truncation.** An 8,036-token prompt with `num_ctx` 4096 returned HTTP 200 with `prompt_eval_count` 2050. Ollama keeps only about half the window, and the system message went first: the model answered "What is the secret word?" wrong. Nothing in the response says so. With `truncate: false`, a prompt of 9,027 tokens gets HTTP 400 `exceed_context_size_error` with the exact token count in 0.12 to 0.13 s ([raw output](notes/results/2026-12-26/ollama-probes-truncate-think-roles.txt), probe 1), so the gateway sends that on every call. A prompt that fits can still overflow while the answer is generated: Ollama then shifts the context and drops the oldest tokens, again with HTTP 200. The gateway flags that after the call (`context_shifted`, `finish_reason` `length`). Ollama's `shift: false` would stop it instead, but it is a runner flag, and any other client that disagrees about it makes Ollama restart the runner, so it is not used.
4. **Thinking.** qwen2.5:1.5b with `think: true` answers HTTP 400 "does not support thinking", which used to trip its breaker and end a request with 502. qwen3:8b with `think` unset does think: 192 tokens to answer "5", in `message.thinking`, which used to be dropped. `/api/show` lists each model's capabilities. With `format` set, qwen3 still thinks, but `eval_count` then covers only the constrained answer: 355 characters of thinking and an `eval_count` of 7, while `prompt_eval_count` rose from 25 to 125, so the thinking was counted as prompt. `eval_duration` (0.14 s) missed most of the 3.1 s call ([raw output](notes/results/2026-12-26/ollama-probes-truncate-think-roles.txt), probe 2). The gateway adds an estimate of the thinking tokens (thinking characters / 4) to the completion tokens, takes it out of the prompt tokens so the total stays as Ollama counted it, and marks `usage_estimated`. For the same reason those calls feed the run-time average from the wall time, and only when nothing was queued ahead of them.
5. **Model swaps.** At `num_ctx` 4096, Ollama predicts 19.4 GiB for qwen3:32b and 5.4 GiB for qwen3:8b ([log](notes/results/2026-12-26/ollama-log-excerpts.txt), lines 2046 and 2597) against 24.5 GiB of Metal memory ([log](notes/results/2026-12-26/ollama-log-gpu-memory.txt), line 16), so the two cannot be loaded together and the first fallback in the chain swaps models. A qwen3:8b call that falls back from a busy qwen3:32b waits for all of qwen3:32b's queued calls and then a cold load: in a burst at 16:00, four qwen3:8b calls that fell back while qwen3:32b still had calls queued took 30.4 to 36.3 s, and once qwen3:8b had loaded, these 36 token answers finished 1.7 to 2.3 s apart ([call log](notes/results/2026-12-26/calls-first-live-bursts.jsonl), lines 29 to 32). Low free system RAM can force a swap too. `GATEWISE_EXCLUSIVE='[["qwen3:32b", "qwen3:8b"]]'` makes the busy check count qwen3:32b's queue as part of that wait (the measured cold load counts with or without it).
6. **Other details.** A `developer` message is dropped by Ollama without a word: the prompt had 36 tokens and the same answer as with no system message, against 31 tokens and another answer for the same text sent as `system`. So the gateway sends it as `system`. An empty stop string makes the model stop at its first token and return an empty answer (`eval_count` 1) with `done_reason` `stop` and HTTP 200, so it is refused. Both are probes 3 and 4 in the [raw output](notes/results/2026-12-26/ollama-probes-truncate-think-roles.txt). OpenAI style list content is refused by Ollama with HTTP 400, so the gateway joins the text parts itself. A missing model is HTTP 404 ([raw output](notes/results/2026-12-26/ollama-probes.txt)).

## Benchmarks and write-up

The write-up, "Design and Evaluation of gatewise", is on ResearchGate:
https://www.researchgate.net/publication/420022748. The next project built on this gateway, Checked Reasons, is at
https://github.com/Sweet217/checked-reasons.

`bench/bench.py` runs the experiments of the write-up on local models only: the speed of each model, gateway
overhead, bursts under a deadline with and without each routing rule, the full chain with and without
`GATEWISE_EXCLUSIVE`, prompts longer than the context window, the overflow guard against real token counts, a failing
model with the breaker on and off, client rate limits, and qwen3's default thinking. Each experiment writes its raw
results to `notes/results/article-bench/`. With Ollama and the compose stack running, the results are rebuilt with:

```bash
uv run python bench/bench.py all               # every experiment above, one after the other
uv run python bench/bench.py overflow_control  # not in "all": a control with a window that fits, refusals cold and warm
uv run python bench/overflow_sizes.py          # characters and guard estimate of each overflow prompt
```

Of the files the write-up reads, four in `notes/results/article-bench/` do not come from `bench.py`:
`overflow_sizes.json` is written by `bench/overflow_sizes.py`, `listing-call.json` and `dashboard-bursts.jsonl` were
copied from the `logs/calls.jsonl` of the gateway on :8000, and `ollama-truncation-warnings.log` holds the truncation
warnings copied from Ollama's log. `dashboard-cold-bursts.jsonl` and `dashboard-cold-bursts-ollama.txt`, copied the
same way, back the engineering log's account of the first dashboard bursts and some hand-typed numbers of Sections
IV.H and VIII.C of the write-up (the 1.0 to 1.3 s loads and the average of about 15 s before them). The write-up
also reads `notes/results/2026-12-26/calls-first-live-bursts.jsonl`, so every number in it can be traced to a raw
file. The engineering log and the decision list are in `notes/`.

What the bursts suggest for settings (one M1 Max, chain qwen3:8b then qwen2.5:1.5b, 10 s client timeout): size
`GATEWISE_MAX_INFLIGHT` per model instead of one cap for all, and send the client's own timeout as `X-Deadline-Ms`.
With caps of 4 on qwen3:8b and 16 on qwen2.5:1.5b, bursts of 32 got 12 answers in time on average and no late
answer in 9 runs; one cap of 4 for both got 8, and the deadline rule with no cap got 9, but in the bursts of 8 and 16 it let 9
requests miss the deadline.
A deadline header shorter than the client's timeout added nothing and cost answers.

## Tests

```bash
uv run pytest
```

The tests start a real `redis-server` on a free port and use a scripted fake in place of Ollama, so every path can be forced: an empty bucket, an error, a timeout, an open breaker, a deadline, a client limit, a call too big for any bucket, a prompt too long for a model, a busy, cold or too slow model, a model that cannot think, Redis failing before or after an answer. The real Ollama client is tested against a small HTTP stub that answers with Ollama's own error bodies.
