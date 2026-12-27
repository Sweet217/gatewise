# Decisions

One entry per decision: the problem, the choice, why, what else was considered, and the evidence. Status is one of
built, planned or dropped. When a later result changes a decision, the entry is updated and the change is noted in
`engineering-log.md`.

## Why a gateway first

The project this gateway serves studies automated prompt edits. Any result about an edit is only as good as the calls
behind it. On the first day the stack produced every one of these silently: a prompt cut to fit the context window, a
call answered by a different model than the one asked for, a healthy model taken out by its breaker, and thinking
tokens spent and thrown away. A prompt optimizer library (DSPy and similar) runs inside one program and trusts the
model client. A gateway sits under every call from any program, so it can guarantee things a library cannot: which
model really answered, that nothing was truncated, that quotas held, and that every call is on record. So the gateway
is built and made correct before any optimizer runs on it.

---

## D1. Ollama's native /api/chat, not its OpenAI shim (built)

- Problem: experiments need to control seed, thinking and context size, and need the real token counts.
- Choice: translate the OpenAI request to `/api/chat` with explicit `options` (num_predict, num_ctx, temperature,
  seed) and a top-level `think`.
- Why: the native API takes these as plain fields and returns prompt_eval_count, eval_count and the load and eval
  durations.
- Considered: passing requests straight to Ollama's `/v1` endpoint. Simpler, but the gateway would then depend on how
  the shim maps each field.

## D2. Token buckets in Redis, one Lua script (built)

- Problem: limit how much work each model takes, across many threads and possibly several gateway processes.
- Choice: a token bucket per model counted in estimated tokens (prompt plus max completion), refilled per second, read
  and spent in one Lua script. Charge the estimate before the call, then correct it with the real counts.
- Why: cost on a local GPU scales with tokens, not requests. One script makes refill and spend atomic in Redis.
- Considered: an in-process limiter (wrong as soon as there are two processes); a fixed window counter (allows double
  bursts at window edges); counting requests only (a 4,000-token call would cost the same as a 10-token one).

## D3. A fallback chain, strongest first (built)

- Choice: qwen3:32b, then qwen3:8b, then qwen2.5:1.5b. "auto" starts at the top. A request for a model in the chain
  can only fall to models below it. A model outside the chain gets no fallback.
- Why: the caller states the best model it accepts; the gateway never upgrades silently, and never substitutes a model
  the caller did not allow.

## D4. A circuit breaker in Redis (built; counting rules changed in D12)

- Choice: after 3 failures in 60 s, skip the model for 30 s. State lives in Redis keys with TTLs.
- Why: a broken model should cost one fast skip, not a timeout per request.

## D5. One JSON line per request (built)

- Choice: `logs/calls.jsonl` with call id, client, requested and served model, every attempt with its outcome and
  latency, usage, the prompt id and version headers, the experiment id, a sha256 of the messages, and the parameters.
  Prompt and answer text only when GATEWISE_LOG_BODIES=1.
- Why: Prometheus is for dashboards and aggregates; the analysis needs the raw record per call. Bodies are off by
  default so the log can be shared.
- Update (review round, 2026-12-26 evening): "one line per request" now includes bodies less than 64 KiB over the
  size limit (413 `body_too_large`) and crashes (500 `internal_error`). Both used to skip the log, so they were
  invisible to the analysis. A body 64 KiB or more over the limit is refused by waitress with a plain-text 413 before
  the gateway sees it, and is not logged (engineering log, 2026-12-27). A 503 for Redis also keeps the attempts made
  before Redis failed.

## D6. Create metric series at zero on startup (built)

- Evidence: the breaker panel showed 0 after a real opening (engineering log, 2026-12-26).
- Why: a labeled counter that appears already at 1 loses its first event in `rate()` and `increase()`.

## D7. Send num_ctx per model, default 4096 (built)

- Evidence: with Ollama's default 32k context, qwen3:32b was predicted at 23.8 GiB, evicted the other models, and put
  only 58 of 65 layers on the GPU; calls timed out at 120 s (`results/2026-12-26/ollama-log-excerpts.txt`).
- Why: at 4096 the 32b model runs fully on the GPU at about 21 GB.
- Considered: a per-request num_ctx. Rejected: changing num_ctx makes Ollama reload the model.

## D8. Bind every service port to 127.0.0.1 (built)

- Why: Redis, Prometheus and Grafana have no auth in this setup.

---

Hardening round, 2026-12-26 evening. Each item answers a probe result (engineering log, "probing Ollama"). All
built: 274 tests passed at the end of the round and the 13 live checks passed (engineering log, "hardening round
results").

## D9. Refuse prompts that do not fit, never let Ollama cut them (built)

- Before: an 8,036-token prompt at num_ctx 4096 was cut to 2,050 tokens with HTTP 200 and the system prompt lost.
- Choice: before each attempt, estimate the prompt tokens conservatively (3 characters per token plus a few per
  message). If that plus max_tokens is over the model's num_ctx, skip the model as "too_long" and try the next one
  whose context fits. If none fits, answer 400 with OpenAI's error code `context_length_exceeded` (param
  `messages`) and the numbers. The request outcome label in the metrics and the call log is `context_overflow`.
- Why: a clear refusal can be fixed by the caller; a silent cut corrupts the result. 3 characters per token was chosen
  as safer than the 4.5 for English measured by probe 8, on the idea that dense text packs fewer characters into a
  token. Later measurement (engineering log, benchmarks of 2026-12-26) corrected both parts: this project's English
  docs run at 3.5 to 4.1 characters per token and its Python at 3.8 to 4.4, so the factor overestimates both, while
  hex runs at 1.13, Base64 at 1.34 and short key and value records at 2.1 to 2.2, so the factor underestimates them.
  It errs both ways, and Ollama's exact count is what keeps the promise.
- Changed from the work list: the list said 413 "context_overflow". OpenAI answers an over-long prompt with 400
  `context_length_exceeded`, and the OpenAI SDKs and LiteLLM map that code to a context-window error, so a client
  can handle it. A 413 would look like a body-size problem to them. The guard is a first filter only: every call
  also sends `truncate: false`, and Ollama's exact count is what keeps the promise (finding 3).
- Considered: raising num_ctx per request (D7: forces a reload); detecting the cut after the call from
  prompt_eval_count (unreliable, because a cached prompt prefix also lowers that count).

## D10. Wait-aware fallback: skip a model that is busy (built)

- Before: Ollama serves one request per model at a time, so in a burst the queue wait ate the timeout, and healthy
  models timed out and opened their breakers.
- Choice: a per-model limit on calls in flight, held as leases in Redis (a sorted set scored by lease expiry, so a
  crashed gateway cannot leave the model locked). A model at its limit is skipped as "busy". The gateway also keeps a
  moving average of each model's call time; if a request has a deadline and the expected queue wait is already longer
  than the time left, the model is skipped as busy too.
- Why: this is the "smart" part of the fallback. Falling back while the call can still meet its deadline beats
  waiting in a queue until it cannot.
- Open point from the 16:00 burst: a fallback to a cold model that must replace a busy one first waits for that
  model's calls. The 4 calls that fell back to qwen3:8b took 30.4 to 36.3 s: about 26.6 s went to waiting for
  qwen3:32b's calls (one running, three waiting) to finish so Ollama could unload it, and about 2.8 s to the qwen3:8b
  load; once qwen3:8b had loaded, these 36 token answers finished 1.7 to 2.3 s apart
  (`results/2026-12-26/ollama-server-full.log` lines 3005, 3108, 3114 and 3324, and
  `results/2026-12-26/calls-first-live-bursts.jsonl` rows 28 to 32; wording corrected on 2026-12-27). Whether to
  prefer waiting when the fallback is cold is left for a later measurement.
- Final rule after the review round (engineering log, "review findings"):
  - This call's own run time is the model's average run time, or max_tokens times its average seconds per
    completion token when that is less. Only calls that run feed the averages, so a plain average let one long
    call keep short requests off an idle model for good.
  - If that alone does not fit in the budget, the model is skipped as `too_slow`, even when idle. When every model
    is too slow the answer is 504 with x-should-retry false, not 429: a retry with the same deadline cannot work.
  - Busy: the calls ahead (in flight x average run time) plus this call's own run time must fit. Same as before for
    calls of average size; a short call can now fit behind long ones.
  - Cold: refuse and warm up when the load plus this call's run would not fit (before: only the load), and when the
    load time is unknown under a deadline shorter than the timeout, except on the last model. The warm-up is timed
    and feeds the cold average. No warm-up while another model of the exclusive group is loaded, busy or loading,
    because the load would unload the model this request falls back to.
  - Calls feed the cold average too. Since 2026-12-27 (engineering log, that day's entries), a call's reported
    `load_duration` counts when it is over 1 s (`COLD_LOAD_S`) and the call found the model unloaded or could not tell
    (/api/ps did not answer), or when it is over 5 s (`RELOAD_S`) even if the model was listed as loaded, because then
    the model was unloaded after the call was admitted (for example by a model of its exclusive group). A call to a
    model that is already loaded can report just over 1 s (up to 1.48 s in the call logs); four such samples once
    pulled qwen3:32b's average from about 15 s to 6.9 s. Any reported load over 1 s also clears the cached
    loaded-models list (`forget_resident`).
  - The lease is released when the reply to its acquire is lost, and the in-flight gauge is each process's own
    count.

## D11. Thinking: drop it where the model cannot think, and return it where it can (built)

- Before: think=true failed with HTTP 400 on qwen2.5:1.5b and counted as a model failure; qwen3 thinking was dropped.
- Choice: read each model's capabilities from `/api/show` once; drop `think` for models without the thinking
  capability and note it on the attempt; return thinking as `reasoning_content`; add GATEWISE_DEFAULT_THINK.
- Why: qwen3 thinks by default and spends max_tokens on it, so the caller must see and control it.
- Found live: think false sent to a model that cannot think was also marked `think_dropped`, which would overcount
  drops in any analysis. Now `think_dropped` means only "asked for thinking and did not get it", and the call log's
  `think_sent` is the value really sent to Ollama.

## D12. Count only real failures in the breaker (built)

- Before: timeouts caused by queueing or by the client's own deadline counted as model failures.
- Choice: Ollama's busy answer (HTTP 503), a prompt that is too long, a feature the model lacks and a missing model
  (404) fall back without a breaker count; any other request error from Ollama (HTTP 400 or another 4xx) goes back to
  the client and counts nothing. Only a 5xx other than 503, a connection error, a reply that is not valid JSON, and a
  timeout at the model's own limit count, and that timeout only when no call was queued ahead of it and the model was
  not known to be unloaded. The counter and its expiry are set in one step.

## D13. Give back the tokens of a timed-out call (built)

- Evidence: when the client gives up, Ollama stops generating (probe finding 2 in the engineering log).
- Choice: a timeout and a deadline refund the whole estimate, like every other failure. A call that timed out while
  queued never ran at all.
- History: the first build kept the charge ("the model may have run until then"), against this decision. The review
  showed the cost in a scratch test with a frozen clock: four requests with a 1 s deadline and max_tokens 4,000 left
  the default 20,000 token bucket at 3,960, so 16,040 tokens were charged for nothing, about 40 s of refill at the
  default 400 per second. (An earlier version of this note said every client's next call skipped the model for
  about 40 s; a call goes down the chain only while the bucket holds less than that call's own cost, so that
  overstated it.) Overload is handled by the in-flight cap and the busy check, so the bucket does not need to double
  as one.

## D14. Charge the difference when a call used more than estimated (built)

- Why: the bucket must reflect real use. A call that costs more than its estimate leaves the bucket below zero.
  Until the debt is repaid, calls for that model go to the next model in the chain, or get a 429 with Retry-After
  when no model can take them.

## D15. Validate every number and refuse what is not supported (built)

- Before: a negative max_tokens refilled the bucket and asked Ollama for unlimited output.
- Choice: range checks on max_tokens, temperature, top_p, seed and the deadline; list content with text parts is
  joined; response_format maps to Ollama's format; stop, top_p and top_k pass through; stream, n > 1, tools and
  logprobs are refused with 400 instead of being ignored.
- Why: a parameter that is silently ignored makes a call look like it did something it did not.

## D21. Keys that describe Ollama are shared across experiment gateways (built)

- Problem: the README advised a separate GATEWISE_KEY_PREFIX for an experiment gateway next to the live one. That
  also split the in-flight leases, but both gateways fill the same per-model queue in the one Ollama. With a cap of
  1 on each, Ollama got 2 calls for the model, and each gateway thought the queue was short.
- Choice: GATEWISE_SHARED_PREFIX (default "gatewise") for leases, timing averages and warm-up flags, the state of
  the Ollama instance. GATEWISE_KEY_PREFIX keeps the buckets and breakers, the state of one gateway's experiment.
- Considered: deriving the shared key from the Ollama URL. Rejected: 127.0.0.1 and localhost would split it again,
  and an explicit setting is easier to see in a launch command.

## D16 to D20. Smaller items (built)

- D16: JSON 503 when Redis is down, instead of an HTML 500.
- D17: the client 429 uses the bucket's real wait in Retry-After.
- D18: `/v1/models` lists the chain and the local models.
- D19: record load time per call and count cold loads per model. Since 2026-12-27 a load counts when it is over 1 s
  and the call found the model unloaded or could not tell (/api/ps did not answer), or when it is over 5 s even if the
  model was listed as loaded, because then the model was unloaded after the call was admitted (D10, cold).
- D20: a failed call-log write must not turn a served answer into an error; it is counted instead.

## D22. Run Ollama as a Homebrew service (built)

- Problem: Ollama was started by hand from a terminal session (`ollama serve`). It stopped whenever that session
  stopped, and its log lived in a temporary folder.
- Choice: `brew services start ollama`. launchd keeps it running and restarts it after a reboot. The log is
  `/opt/homebrew/var/log/ollama.log`.
- Side effect to keep in mind: the Homebrew service sets `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`
  (an 8-bit KV cache), and keep-alive is back to Ollama's default of 5 minutes (it was 10). Every number before
  2026-12-26 21:13 was measured with flash attention off and an f16 KV cache. The 8-bit cache halves the KV memory,
  which helps 32b on a 32 GB Mac, but it can change outputs slightly, so any study that needs identical outputs must
  check determinism under this setting first.
- Considered: editing the service file to turn both off. Rejected for now: Homebrew rewrites that file on every
  upgrade, so the change would not last.

