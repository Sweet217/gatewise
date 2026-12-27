# Engineering log

Newest entries at the bottom. Times are local (America/Mexico_City). Machine: a 32 GB Apple Silicon Mac, Ollama
0.32.1, models qwen3:32b, qwen3:8b and qwen2.5:1.5b. Raw files are under `results/`.

---

## 2026-12-26: first build

What was built (commit d1bf4f1): a Flask app served by waitress with an OpenAI style `/v1/chat/completions`, in front
of Ollama's native `/api/chat`. Redis token buckets per model and per client, a fallback chain
qwen3:32b, then qwen3:8b, then qwen2.5:1.5b, a Redis circuit breaker, Prometheus metrics, a Grafana dashboard, and one
JSON line per request in `logs/calls.jsonl`. The reasons for each part are in `decisions.md` (D1 to D5, D8).

Tests: 27 passed (real redis-server started by the test suite, a fake Ollama).

## 2026-12-26 about 15:52: first live burst failed

Setup: the gateway on port 8000, qwen3:32b bucket 1500 tokens with 5 tokens/s refill, default timeout 120 s, no
num_ctx sent (so Ollama used its default context). Six parallel calls with max_tokens 400.

Result (`results/2026-12-26/calls-first-live-bursts.jsonl`, first 6 lines):
- 3 calls were rate limited on 32b and fell to 8b. Two answered in 5.7 and 6.6 s.
- 3 calls went to 32b and all timed out at 120 s, then fell to 8b, which answered in 14 to 27 s. Whole requests took
  135 to 148 s.
- 1 call was rate limited on 32b, timed out on 8b at 120 s, and was finally served by qwen2.5:1.5b after 147 s.
- Three timeouts in a row opened the 32b breaker, although the model was healthy.

A second burst of 6 (lines 7 to 12) repeated it: 4 rate limited to 8b (1.0 to 3.7 s), 2 timed out on 32b at 120 s.

Why (server log, `results/2026-12-26/ollama-log-excerpts.txt`):
- With no num_ctx, Ollama loaded every model at n_ctx 32768.
- For qwen3:32b it predicted 23.8 GiB and evicted the other models; only 58 of 65 layers fit on the GPU
  ("offloaded 58/65 layers"), so the rest ran on the CPU and generation became very slow.
- Ollama runs one request per model at a time (OLLAMA_NUM_PARALLEL 1), so the slow calls queued behind each other and
  the queue wait counted against the 120 s timeout.
- Loading 8b next to 32b forced more evictions and reloads.

Fix: the gateway now sends num_ctx per model (default 4096), and the 32b timeout is 300 s in the launch settings.
Decision D7.

## 2026-12-26 about 15:58 to 16:01: after the num_ctx fix

Single warm calls, 200 tokens (lines 13 to 18): qwen3:32b 22.9 s cold then 11.3 s warm, qwen3:8b 7.1 s cold then
3.7 s, qwen2.5:1.5b 2.7 s cold then 1.6 s. 32b now runs fully on the GPU at about 21 GB.

Burst of 6, max_tokens 200 (lines 19 to 24): all 6 served by 32b, finishing at 18.2, 24.6, 30.7, 37.4, 45.0 and
52.6 s. They fit in the bucket, and Ollama served them one at a time, about 7 s apart.

Burst of 8, max_tokens 300 (lines 25 to 32): 4 served by 32b (3.8 to 26.6 s). 4 were rate limited and fell to 8b,
which took 30.4 to 36.3 s against 3.7 s warm on its own, because 8b had to load while 32b was resident. So a fallback
to a cold model was slower than waiting for the warm one. This is a finding to keep: a fallback is only fast if its
model is already loaded.

Dashboard check: Prometheus target up, all 10 Grafana panels showing data, fallback share 32.5% over the window.

## 2026-12-26: breaker panel showed 0 after a real opening

A labelled Prometheus counter that first appears already at 1 has no earlier sample, so `rate()` and `increase()`
miss that first event. The breaker had opened once and the panel said 0. Fix (commit 3e9ff6c): create every expected
series at 0 at startup (`Metrics.prime`), with a test. Decision D6.

## 2026-12-26 about 19:20: probing Ollama before the hardening round

Goal: know exactly how Ollama behaves before changing the gateway, instead of guessing. Raw output in
`results/2026-12-26/ollama-probes.txt`, scripts in `probes/`. Findings:

1. One request per model at a time. Three parallel qwen3:8b calls finished at 3.2, 6.1 and 8.9 s.
2. When the client gives up, Ollama stops that generation. A short call right after abandoning a 700-token generation
   at 2 s took 0.31 s.
3. Silent truncation. An 8,036-token prompt with num_ctx 4096 returned HTTP 200 with prompt_eval_count 2050. The
   server log says "truncating input prompt limit=2050 prompt=8036 keep=4". The system message was lost and the
   answer was wrong ("The secret word is lazy"). Nothing in the response says it happened.
4. Thinking. qwen2.5:1.5b rejects think=true with HTTP 400. qwen3:8b thinks when think is unset, returns the thinking
   in message.thinking, and counts it in eval_count (192 tokens to answer "5"). The gateway was dropping it.
5. format "json" and a JSON schema both work.
6. A missing model is HTTP 404.
7. OpenAI-style list content is HTTP 400 on Ollama's native API.
8. stop and top_p work. load_duration shows cold loads (3.7 s for 8b, 0.12 s warm).

What this means for the gateway as it was:
- Finding 3: any prompt over num_ctx is answered from a cut prompt with no warning.
- Findings 1 and 2: timeouts under a burst are mostly queue wait. They tripped the breaker of a healthy model, and
  the tokens charged for a call that Ollama then stopped were never given back.
- Finding 4: a think=true call that falls back to qwen2.5:1.5b fails there, counts as a model failure, and ends
  as a 502. Thinking text was thrown away.
- Finding 7: OpenAI clients that send list content got 502 from every model.
- Reading the code also showed that a negative max_tokens makes the estimated cost negative, which refills the
  bucket, and Ollama reads num_predict -1 as unlimited.

## 2026-12-26 about 19:30: hardening round started

A review and fix workflow started on the gateway: 4 reviewers (limits, routing, API, ops and tests), each checked by
an adversarial verifier; one implementer; 3 reviewers on the resulting diff; a fix pass; then live checks on qwen3:8b
and qwen2.5:1.5b. The work list and the reason for each item are decisions D9 to D20 in `decisions.md`.

Results: pending. They will be added here with the test counts and the live check table.

## 2026-12-26 about 20:30 to 21:00: review findings on the hardening diff, and fixes

Reviewers read the uncommitted hardening diff and confirmed 17 defects with scratch tests (none of them edits the
gateway). All were fixed in the same diff, each with a test. To check that each test really covers its fix, every
fix was reverted on its own in a scratch copy and the suite run again: each revert failed the test written for it.
Tests: 273 passed (`uv run pytest -q`), up from 244 before this round.

Routing (decision D10):
- One long call locked an idle model out. The first sample sets the run-time average directly, and the busy rule
  was (in flight + 1) x run time. One 2,000-token call that ran 100 s made every 30 s request skip the idle model,
  even with max_tokens 5. Only calls that run feed the average, so it never moved, and the client got a 429 that no
  retry could clear. Fix: this call's own run time is scaled by max_tokens (seconds per completion token), and an
  idle model that is still too slow is `too_slow`, answered with 504 and x-should-retry false.
- A cold model was never warmed when the deadline covered the load but not load plus run (refused as busy, no
  warm-up). Fix: the cold check counts load plus run.
- A cold model with no measured load time was called under a short deadline. The load ate the deadline, the chain
  ended with a 504 while a loaded model sat idle, and nothing was learned. Fix: refuse and warm it (not the last
  model of the chain), and time the warm-up so the cold check has a number next time.
- A warm-up could unload the exclusive-group model the same request fell back to, and that model's busy check could
  not see the load. Fix: no warm-up while another group member is loaded, busy or loading.

Charges (decision D13): timeouts and deadlines kept their charge, against D13. Four 1 s deadlines drained a bucket
to 3,960 of 20,000 tokens. Now refunded.

Redis:
- A Redis error after a model had run dropped that attempt from the 503 and the call log. Now kept.
- A lost reply to the lease acquire left the lease in Redis for 150 s. Now released at once.
- The in-flight gauge copied the shared count, so it went stale with two processes or two threads. Now each process
  counts its own calls, and the dashboard sums them.
- A separate key prefix for an experiment gateway also split the leases (decision D21).

API and records:
- A body nested 5,000 levels deep (10 KB) crashed the validator with RecursionError: a 500 and no log line. The walk
  is now iterative and refuses more than 64 levels with a 400.
- Bodies over the size limit and crashes wrote no call log line (D5 update).
- Tests were added for the lease length (budget plus 30 s), for a timeout at the model's own limit under a long
  deadline (it counts toward the breaker), and for the refund after a 404.
- decisions.md D9 still said 413 "context_overflow"; the code answers 400 `context_length_exceeded`. D9 now records
  the change and why.

Probes: README findings 3, 4 and 6 had numbers with no raw file. They were re-measured at 20:56 on the small models
(`probes/ollama_truncate_think_roles.py`, raw output in `results/2026-12-26/ollama-probes-truncate-think-roles.txt`):
- truncate false: HTTP 400 with the exact count (9,027 tokens) in 0.12 to 0.13 s with the model loaded.
- format with thinking: eval_count 7 for 355 characters of thinking, and prompt_eval_count rose from 25 to 125, so
  the thinking is counted as prompt. The README used to say "8 tokens instead of 173" with no record; it now quotes
  this run.
- A developer message is dropped (same prompt size and answer as no system message), and an empty stop string
  returns "" with done_reason stop.
- A load call answers done_reason "load" with no load_duration, so warm-ups are timed on the wall clock.
The 24.5 GiB of Metal memory in finding 5 is from the server log (`results/2026-12-26/ollama-log-gpu-memory.txt`).

Live checks of these fixes through the running gateway: not done yet.

## 2026-12-26 about 21:05 to 21:12: hardening round results

Review (raw record: `results/2026-12-26/hardening-review.json`):
- 4 area reviewers (limits, routing, API, operations and tests) reported 60 findings. Their verifiers confirmed 58 as
  real and not already on the work list, and upheld 12 objections to the work list itself (for example 400
  `context_length_exceeded` instead of 413, D9).
- After the implementation (244 tests passing), 3 reviewers read the diff and reported 24 findings. The 17 that were
  not nits were fixed, each with a test. To check the tests, each fix was undone one at a time on a copy of the repo,
  and every undone fix made its own test fail. 273 tests passed.

Live checks on qwen3:8b and qwen2.5:1.5b (in-process app, its own Redis key prefix; raw:
`results/2026-12-26/live-checks-small-models.json`, script `probes/livecheck_small_models.py`). 13 of 13 passed:
- plain call; think true falling back to a model that cannot think (think dropped, no breaker count, 200);
  reasoning_content returned;
- a 30,148-character prompt refused with 400 `context_length_exceeded` in 5 ms with no Ollama call (estimated
  10,100 tokens against num_ctx 4096), and served by qwen2.5:1.5b when only that model had num_ctx 16384 (real
  prompt 6,298 tokens, so the 3.0 characters per token guard overestimated by about 60%, as intended);
- JSON object and JSON schema output; busy fallback with a cap of 1 (second call served by qwen2.5:1.5b in 0.21 s,
  no lease left behind); a 300 ms deadline answered 504 in 0.31 s with no breaker count; the refusals (negative
  max_tokens, image part, stream, tools); `/v1/models` and the new metrics; one call-log line per request.

Found live: `think_dropped` was also set when the client sent think false to a model that cannot think. Fixed
(D11), with a test. 274 tests pass.

## 2026-12-26 21:13: Ollama moved to a Homebrew service

The hand-started `ollama serve` was stopped and `brew services start ollama` started it under launchd (D22). Its
full log up to then is kept in `results/2026-12-26/ollama-server-full.log`. The service runs with flash attention on
and an 8-bit KV cache, so the numbers below are not directly comparable with the earlier ones.

## 2026-12-26 21:14 to 21:16: the rebuilt gateway, live

Settings: the launch config (qwen3:32b bucket 1,500 tokens at 5 per second, qwen3:32b timeout 300 s, default
max_tokens 256), everything else default (in-flight cap 4 per model, no exclusive groups). Raw output:
`results/2026-12-26/live-rebuilt-singles.txt` and `live-rebuilt-burst.txt`; per-call detail in the call log.

Single calls, think false (answers of 26 to 38 tokens), cold then warm: qwen3:32b 20.5 s (16.2 s of it loading) then
3.6 s; qwen3:8b 4.4 s then 1.1 s; qwen2.5:1.5b 2.3 s then 0.4 s.

Burst of 8, max_tokens 300, the same command as the 16:00 burst:
- Before the rebuild (16:00): 4 served by 32b in 3.8 to 26.6 s; 4 rate limited and sent to 8b, which had to load,
  30.4 to 36.3 s.
- After (21:14): 32b was not loaded at the start (14.6 s load). 4 served by 32b in 18.6 to 30.3 s, waiting 0 to
  11.6 s in Ollama's queue. The other 4 were skipped as busy (4 in flight, the cap) and served by 8b, which was
  loaded, in 1.2 to 4.4 s. No timeouts, no breaker openings.
- Not like for like: this time 32b was cold and 8b was warm, the reverse of 16:00. What changed for certain is the
  reason for the fallback (busy at the in-flight cap, decided before the call, instead of an empty bucket) and that
  every attempt now records whether its model was loaded and how long it queued.

Same burst with a 20 s deadline per request: all 8 answered inside the deadline, in 4.0 to 17.3 s: 2 by 32b, 4 by
8b, 2 by qwen2.5:1.5b. The busy rule sent calls down when "calls ahead times about 4.0 s, plus this call" would not
fit. No 504. 8b and qwen2.5:1.5b had been unloaded by then and loaded again (12.6 to 13.7 s), so with all three
models in use they did not stay loaded together. `GATEWISE_EXCLUSIVE` exists for this case and was not set in this
run; measuring when to set it is still open (D10, open point).

Dashboard (`results/2026-12-26/dashboard-after-rebuild.jpg`): all 12 panels show data, including the new in-flight
and cold-load panels. The hourly counters showed fractions (5.17 cold loads) because `increase()` extrapolates;
they are now wrapped in `round()`.
