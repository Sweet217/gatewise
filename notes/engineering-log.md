# Engineering log

Newest entries at the bottom. Times are local (America/Mexico_City). Machine: a 32 GB Apple Silicon Mac, Ollama
0.32.1, models qwen3:32b, qwen3:8b and qwen2.5:1.5b. Raw files are under `results/`.

---

## 2026-12-26: first build

What was built (commit d1bf4f1): a Flask app served by waitress with an OpenAI style `/v1/chat/completions`, in front
of Ollama's native `/api/chat`. Redis token buckets per model and per client, a fallback chain
qwen3:32b, then qwen3:8b, then qwen2.5:1.5b, a Redis circuit breaker, Prometheus metrics, a Grafana dashboard, and one
JSON line per request in `logs/calls.jsonl`. The reasons for each part are in `decisions.md` (D1 to D5, D8).

Tests: 26 passed (real redis-server started by the test suite, a fake Ollama); the priming test of 3e9ff6c made it 27.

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
which took 30.4 to 36.3 s. 8b was not loaded and did not fit next to 32b, so Ollama first waited for qwen3:32b's calls
(one running, three waiting) to finish so it could unload it, and only then loaded qwen3:8b: it decided to evict at
16:00:33.66, the last qwen3:32b answer ended at 16:00:59, the qwen3:8b load began at 16:01:00.02, and it took 2.8 s
(`results/2026-12-26/ollama-server-full.log` lines 3005, 3108, 3114 and 3324). Once 8b had loaded, these 36 token
answers finished 1.7 to 2.3 s apart. So about 26.6 s of the fallback's time went to waiting for qwen3:32b's calls and
about 2.8 s to the qwen3:8b load (wording corrected on 2026-12-27, see that entry). This is a finding to keep: a
fallback is only fast if its model is already loaded, and a cold fallback that must replace a busy model first waits
for that model's calls.

Dashboard check: Prometheus target up and the panels showing data (no screenshot kept).

## 2026-12-26: breaker panel showed 0 after a real opening

A labeled Prometheus counter that first appears already at 1 has no earlier sample, so `rate()` and `increase()`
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

A review and fix round started on the gateway: a review by area (limits, routing, API, and operations, which covered
the tests), with every finding checked against the code before it was accepted; the changes; a second review of the
resulting diff; a fix pass; then live checks on qwen3:8b and qwen2.5:1.5b. The work list and the reason for each
item are decisions D9 to D20 in `decisions.md`.

Results: in the 21:05 to 21:12 entry below, with the test counts and the live check table.

## 2026-12-26 about 20:30 to 21:00: review findings on the hardening diff, and fixes

The review of the uncommitted hardening diff confirmed 17 defects with scratch tests (none of them edits the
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

Live checks of these fixes through the running gateway: in the 21:05 to 21:12 entry below.

## 2026-12-26 about 21:05 to 21:12: hardening round results

Review (raw record: `results/2026-12-26/hardening-review.json`):
- The review by area (limits, routing, API, and operations, which covered the tests) produced 60 findings. Checked
  against the code, 58 were real and not already on the work list, and the work list itself was corrected in 12
  places (for example 400 `context_length_exceeded` instead of 413, D9).
- After the implementation (244 tests passing), a review of the diff produced 24 findings. The 17 that were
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
`results/2026-12-26/live-rebuilt-singles.txt` and `live-rebuilt-burst.txt`; per-call detail in
`results/2026-12-26/live-rebuilt-calls.jsonl` (the 22 lines from 21:14:02 to 21:15:20, copied from the gitignored
`logs/calls.jsonl`). The header of `live-rebuilt-burst.txt` says think was left to each model's default; that is
wrong: `scripts/smoke.py` sends think false unless told otherwise, and every call of both bursts has `think` false
in the call log.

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

One line of this deadline burst (call `f428bc9f778343bdad4ef326b3858776`, 21:15:20, skipped as busy on qwen3:32b and
served by qwen3:8b after a 12.6 s load; line 17 of `live-rebuilt-calls.jsonl`) is copied to
`results/article-bench/listing-call.json`, pretty printed, for Listing 1 of the write-up.

Dashboard (`results/2026-12-26/dashboard-after-rebuild.jpg`): all 12 panels show data, including the new in-flight
and cold-load panels. The hourly counters showed fractions (5.17 cold loads) because `increase()` extrapolates;
they are now wrapped in `round()`.

## 2026-12-26 22:09 onward: benchmarks for the write-up

Script `bench/bench.py`, raw results in `results/article-bench/` (one JSON file per experiment, and the call log of
every benchmark gateway in `calllogs/`). Console output: `run.log` is run 1. Its overhead and burst JSON files are in
`run1-lookahead0/` (see the harness bug below), with a copy of the same log; its other experiments (breaker, rate
limit, thinking, overflow, estimator, full chain) are the top-level JSON files. The full chain is `burst32.json`,
named for the qwen3:32b chain, not for a burst size; it holds bursts of 8. The experiment with bursts of 8, 16 and 32
is `burst.json`. `run2.log` holds the overhead and burst reruns, and `run3.log` holds `overflow_control`. In the
console logs the repository path is written as `<repo>`. Every gateway runs inside the benchmark process on its own
port with its own Redis prefix (`gwbench-<setup>`), so the gateway on :8000 is not touched. Only local models.

Findings while running them:
- Overhead: the difference of medians, direct against through the gateway, is about 9 to 13 ms, but two calls to
  the same model differ by more than that, and one direct call hit a 6 s model reload, which made the mean
  difference negative. The clean measure is the gateway's own time: client time minus the model call as timed inside
  the gateway. Median 12 to 13 ms, p95 under 19 ms. A Redis round trip to the Docker container is about 0.37 ms and
  the gateway makes about 9 per request, about 3.3 ms, roughly a quarter of that time.
- Bursts, first run: the in-flight cap of 4 is a fixed ceiling per model, so qwen2.5:1.5b, which answers in about
  0.6 s, was held to 4 calls per burst although it could finish about 16 within a 10 s deadline. Cap and deadline
  together answered 8 of 8 every time and refused the rest at once, but stopped at 8 for bursts of 16 and 32. The
  deadline rule alone answered more (about 10 of 16) but let a few calls finish after the deadline, because all the
  calls of a burst are admitted at once on the average measured before it. Two setups were added: caps sized to each
  model's speed (qwen3:8b 4, qwen2.5:1.5b 16), and the same with a 9 s deadline header for a 10 s client timeout.
- Harness bug, caught from the call logs: the benchmark gateways were started without `channel_request_lookahead=1`,
  which `gateway/__main__.py` sets, so they could not see a client hang up, and the call log recorded 200 for answers
  no client received. Client side numbers do not depend on it, but the record does. Fixed in the harness; the first
  run's overhead and burst results are kept in `results/article-bench/run1-lookahead0/`, and overhead and bursts were
  run again (`run2.log`). The other experiments have no client that leaves early.
- Breaker: opening the breaker deletes its failure count, so after each cooldown a model that still fails costs
  three calls before the breaker opens again (there is no half-open state with one trial call). Measured with a
  0.6 s timeout on qwen3:8b: 9 calls reached it in 40 requests instead of 40.
- Thinking: with `think` not sent and max_tokens 256, qwen3:8b returned 20 empty answers out of 20 (all tokens spent
  thinking, 9.6 s per call), against none with think false (1.8 s per call).
- A counting bug in the benchmark itself: the breaker summary looked for the outcome `breaker_open`, but the gateway
  calls it `circuit_open`. So the `calls_to_failing_model` field in `breaker.json` says 40 with the breaker on, while
  its rows hold 9 timeouts and 31 `circuit_open` attempts on qwen3:8b. The write-up recounts from the raw rows.
- The other experiments of the first run (breaker, rate limit, thinking, overflow, estimator, full chain) have no
  client that gave up (no `client_timeout` in their results), so the missing lookahead does not change them; only
  overhead and bursts were run again.
- Overflow, 28 prompts: direct at num_ctx 4096, all 20 prompts longer than the window came back HTTP 200,
  `done_reason` stop, prompt cut to 2,050 tokens, and every answer said the record was "not present". The only trace
  is a WARN line in the Ollama log ("truncating input prompt limit=2050 prompt=... keep=4 new=2050"), kept in
  `results/article-bench/ollama-truncation-warnings.log`; it also gives the real size of the 1,000-record prompts
  (35,230 to 35,273 tokens), too big to count at num_ctx 32768. Through the gateway nothing was cut: 12 served by
  qwen2.5:1.5b with the whole prompt, 8 refused with 400. 20 skips came from the estimate and 8 from Ollama's own
  count (truncate false), 123 to 159 ms each.
- The 160-record prompts slipped past the estimate (about 3,900 estimated against 5,420 real): short key and value
  records run at 2.1 characters per token. Ollama's refusal caught them, which is the reason truncate false is sent
  on every call and not only when the estimate is close.
- Estimator: qwen3 tokens hold 3.5 to 4.1 characters in this project's English docs, 3.8 to 4.4 in its Python,
  3.6 to 3.75 in JSON, 1.13 in hex and 1.34 in Base64. The 4.5 for English in decisions.md came from probe 8 (18,000
  characters, about 4,038 tokens, `results/2026-12-26/ollama-probes.txt`) and does not hold for this project's own
  text; the write-up uses the measured range. The fixed factor of 3 errs both ways: it skips an
  English prompt once it fills about 72 to 84 percent of the room left after max_tokens, and it lets dense text
  through to Ollama's exact check.
- qwen2.5:1.5b found the needle in all 12 long prompts it served but began with PINEAPPLE in none of them. A control
  on short prompts (`overflow_control`) tells whether that is the model or the length.
- Ollama 0.32.1 keeps finished prompts in a host memory cache (log: "cache state: 11 prompts, 1573.730 MiB (limits:
  8192.000 MiB, ...)", at 23:00:45 during the estimator run; the lines are in
  `results/article-bench/ollama-cache-state.txt`). A prompt sent again soon is answered without prompt processing, so
  latency of the gateway pass in the overflow test is not compared with the direct pass that ran just before it.
- Full chain (`burst32.json`, `calllogs/burst32-*.jsonl`), bursts of 8, 20 s deadline, start state 32b and 1.5b
  loaded: without an exclusive group all 8 were answered (slowest 17.5 to 19.8 s), but loading 8b took 12.2 to 13.6 s
  (3.3 s in calibrate, where it only had to unload an idle 32b) and left only 8b loaded, so the next 32b request would
  pay a reload (9.7 and 14.0 s when 32b replaced 8b in this experiment, 15.8 s onto an empty GPU in calibrate). With
  the group, 6 of 8 were answered, 2 got 429 at once, and 32b and 1.5b stayed loaded.

## 2026-12-26 about 23:09 to 23:29: bursts, second run, and the instruction control

Bursts again with the lookahead fix (`run2.log`, `burst.json`, `calllogs/burst-*.jsonl`). Chain qwen3:8b,
qwen2.5:1.5b, max_tokens 128, client timeout 10 s, 3 runs per cell. Answered in time, per run:

| setup | 8 | 16 | 32 |
|---|---|---|---|
| direct | 8/7/6 | 6/6/6 | 5/5/5 |
| fallback on error | 5/5/5 | 5/5/5 | 5/5/5 |
| in-flight cap 4 | 8/8/8 | 8/8/8 | 8/8/8 |
| deadline rule | 7/8/8 | 9/10/8 | 8/9/10 |
| cap 4 + deadline | 8/8/8 | 8/8/8 | 8/8/8 |
| sized caps + deadline | 8/8/8 | 10/11/11 | 12/12/12 |
| sized caps + 9 s header | 8/8/8 | 10/9/9 | 10/9/10 |

- Direct answered 5 at every size in run 1 and 5 to 8 in run 2: run to run variation of the machine. Fallback on
  error answered 5 in both runs, so the two rows do not differ beyond that.
- Fallback on error never fell back (nothing failed). After the clients gave up, the gateway kept waiting for their
  queued calls: 4 to 5, 17 to 20 and 48 to 52 s of drain after bursts of 8, 16 and 32, and 123 calls logged as 499.
  The router checks for a departed client only between attempts and keeps its upstream connection open, so Ollama
  runs every queued call to the end, although closing the connection would stop it (probe finding 2). Not fixed
  now; listed as future work (cancel an abandoned model call).
- Deadline rule alone: 9 requests late over all runs (1 at 8, then 5, 0 and 3 at 16). The call log has exactly 9
  `deadline` attempts (3 on qwen3:8b, 6 on qwen2.5:1.5b): the gateway cut each one at 10 s, the same moment the
  client gave up, so no work went on afterward. Cause: calls run slower in a burst than alone. In the sized caps
  runs, with queue and load taken out, qwen3:8b ran 2.18 s per call and qwen2.5:1.5b 1.28 s, against 1.33 and
  0.47 s for the warm calls in calibrate with their load (about 0.12 s) also taken out. Sharing the GPU explains
  only part of this: in the fallback on error runs, where every call went to qwen3:8b and qwen2.5:1.5b sat idle, a
  qwen3:8b call still ran for 1.84 s. The averages the busy check used rose during the runs (up to 2.7 s and 1.7 s
  in the `busy` details), but a call admitted at the edge still missed when the calls ahead ran long.
- Overhead, run 2 (`overhead.json`, the one the write-up uses): difference of medians 15 ms on qwen3:8b; the
  gateway's own time has a median of 13.3 ms on qwen2.5:1.5b and 12.5 ms on qwen3:8b, p95 under 21 ms; a Redis round
  trip is about 0.43 ms. The model call is logged in whole milliseconds, rounded down (`int()` in the router), so own
  time can read up to 1 ms high.
- Sized caps (qwen3:8b 4, qwen2.5:1.5b 16) with the deadline rule: best of all, 8, 10.7 and 12 on average, no late
  answer and no 504 in 9 runs, everything else refused at once (slowest 429 of the whole experiment: 82 ms).
- The 9 s header for a 10 s client: also no late answer, but 3 calls ended with 504 at 9 s and fewer were answered.
  With caps that fit the model, a margin only costs answers. Decision: the README recommends sizing caps per model
  and sending the client's own timeout as the deadline.

Instruction control (`overflow_control.json`): qwen2.5:1.5b direct, num_ctx 16384, truncate false, on the 60, 120
and 160 record prompts. It never did both: at 60 records it answered 3 of 4 times with the single word PINEAPPLE
and gave the value once; at 120 and 160 it gave the value 8 of 8 times and never began with PINEAPPLE. So the 0 of
12 through the gateway is the model at these lengths, not the gateway. Same file: qwen3:8b refusing the 160 record
prompt under truncate false took 1.2 to 1.5 s when the model was unloaded and 0.14 s when loaded, so Ollama loads
the model before it counts.

## 2026-12-26 23:30: a stale loaded-models list, found by the dashboard run

The first burst for the dashboard screenshot (8 requests, 20 s deadline, through the gateway on :8000 after about two
idle hours) sent 4 calls to qwen3:32b, which was not loaded, and all 4 ended with 504 at 20 s. The call log shows why:
one of the eight attempts on qwen3:32b (the request that arrived at 23:30:56.515, the first line of the file) says it
was not resident, the other seven say it was. Ollama's log agrees with that one: at 23:30:56 it was evicting models to
make room for qwen3:32b, and the load began at 23:31:01. The call log lines of this burst and of the next one (16
requests at 23:31:32) are in `results/article-bench/dashboard-cold-bursts.jsonl`, copied from the gitignored
`logs/calls.jsonl`; the matching Ollama log lines are in `results/article-bench/dashboard-cold-bursts-ollama.txt`.

Cause: `Catalog.resident` refreshed /api/ps when its copy was older than 2 s, and to stop every thread asking at
once, the first thread marked the copy fresh before its call. The other threads then answered from the old copy,
which after an idle spell was hours old and still listed qwen3:32b. Fix: a stale copy is never answered from. One
thread fetches under a lock; threads that arrive meanwhile wait for it (at most the 0.5 s timeout) and then read the
new list. Test `test_a_stale_loaded_list_is_never_answered_from_while_it_is_refreshed` fails on the old code (seven
of eight concurrent callers saw the stale list) and passes now. 275 tests pass.

The benchmarks were checked for it: in the full chain runs, where the loaded models change between runs, every
attempt's resident flag in the call logs matches the state the run started from (qwen3:32b loaded, qwen3:8b not).
The other benchmarks route between qwen3:8b and qwen2.5:1.5b, which fit in memory together.

## 2026-12-26 23:34 to 23:45: dashboard bursts on :8000, cold and warm

All bursts: `scripts/smoke.py`, full chain qwen3:32b, qwen3:8b, qwen2.5:1.5b, 20 s deadline, max_tokens 128.
Call log: `results/article-bench/dashboard-bursts.jsonl`, lines 1 to 96, copied from the gitignored logs/calls.jsonl
(lines 97 to 120 are the 2026-12-27 retake).

| start | loaded at start | exclusive group | n | answered | 504 | 429 |
|---|---|---|---|---|---|---|
| 23:34:53 (stale-list fix in) | 1.5b only | no | 8 | 3 | 5 | 0 |
| same, 35 s later | | no | 16 | 4 | 8 | 4 |
| 23:37:16 | 1.5b only | yes | 8 | 6 | 2 | 0 |
| same, 35 s later | | yes | 16 | 1 | 9 | 6 |
| 23:39:20 | 32b + 1.5b | yes | 8 | 8 | 0 | 0 |
| same, 37 s later | | yes | 16 | 8 | 0 | 8 |
| 23:43:56 | 32b + 1.5b | yes | 8 | 8 | 0 | 0 |
| same, 36 s later | | yes | 16 | 8 | 0 | 8 |

Gaps in the start column are from the first request of one burst to the first request of the next.

With qwen3:32b warm, the gateway kept every promise: nothing late, the rest refused at once. Starting cold, it did
not. The cold and busy checks admitted calls to qwen3:32b because its averaged load time (an average with factor
0.2, not the last load) plus the average runs fit in 20 s: 6.9 s plus 3 runs of 4.2 s at 23:34:53, and 9.5 s plus 2
runs of 4.0 s at 23:37:16 (the `busy` details of the refused calls say "would not finish within 13.1 s" and
"within 10.5 s"). The real load took 12.0 s in the 23:34:53 burst and 14.0 s in the 23:37:16 burst. The runs
themselves took 3.7 to 4.0 s, as averaged, so the misses came from the load. Calls that fell back to a cold
qwen3:8b also missed (4 of 4 at 23:34:53, 1 of 3 at 23:37:16). The averaged load was low because of the 23:31:32
burst: its four qwen3:32b calls logged load times of 1.0 to 1.3 s, just above the 1 s threshold for a cold load
(`COLD_LOAD_S`), although Ollama's log shows no qwen3:32b load during that burst (it had finished loading at
23:31:15). With factor 0.2, those four samples pulled the average from the 14.6 to 16.2 s loads of 21:14 down to the
6.9 s seen at 23:34:53 (the busy details of the 23:31:32 burst in `results/article-bench/dashboard-cold-bursts.jsonl`,
"would not finish within 4.7 s", put the average at about 15.3 s just before those four samples). Fixed the next day
(see 2026-12-27): only a call that found the model unloaded, or could not tell, feeds the cold average, and later
that day also any call that reported a load over 5 s (`RELOAD_S`). Still a
limitation: the real load time also changes with what has to be evicted. The first dashboard figure used the
23:43:56 pair (Grafana time range 23:43:40 to 23:45:20); it was retaken on 2026-12-27 (see that entry).

## 2026-12-27 00:00 to 01:30: second review round, fixes, and the dashboard retake

A review of the whole write-up, code, README and notes, area by area (numbers, code, text, figures), checked each
problem against the code or the raw files before it was fixed. Most were wording and numbers in the write-up; the
fixes that change code or results are below. Each code fix came with a test that fails on the old code in a scratch
copy and passes now; 278 tests passed at the end of this round.

- `/healthz` answered 200 after Ollama went down, because it read the cached model list. It now asks Ollama on every
  check (2 s timeout) and answers 503 when Ollama does not answer, even after an earlier good answer. `/v1/models`
  and the model lookup still fall back to the last list.
- `gatewise_upstream_seconds` was created at zero for 4 outcomes, but the router records 9 (`too_long`, `busy`,
  `not_found`, `bad_request` and `unsupported` too), so those series first appeared at 1 and `rate()` lost the
  first event. All 9 are primed now. The shared label "other" (models outside the chain) is still not primed.
- The cold-load average took a sample from any call whose `load_duration` was over 1 s, even when the model was
  already loaded. That is how the four 1.0 to 1.3 s samples of the 23:31:32 burst pulled qwen3:32b's average from
  about 15.3 s to 6.9 s and let the 23:34:53 and 23:37:16 bursts send calls that missed the deadline. Now only a call
  that found the model unloaded, or could not tell, feeds the average and `gatewise_cold_loads_total`. Test:
  `test_a_load_reported_by_a_model_that_was_already_loaded_is_not_a_cold_load`.
- `bench.py` counted skips by the breaker under the wrong outcome name (`breaker_open`, the router says
  `circuit_open`), so the summary field `calls_to_failing_model` in `results/article-bench/breaker.json` says 40 for
  both setups. The file is left as recorded; the write-up counts from its rows (9 calls to qwen3:8b with the
  breaker on).
- Docs that promised more than the code does: every error is JSON only for requests the gateway sees (waitress
  refuses a body 64 KiB or more over the limit with its own plain-text 413, and malformed HTTP with 400 or 431); a
  model bucket in debt makes nothing wait (a take that does not fit is refused at once and the call goes to the next
  model or gets 429); the breaker's 60 s window is fixed from the first failure and a success clears the count.
- Wording: a fallback to a cold model was described as slower than waiting for the warm one. The data does not show
  that: in the 16:00 burst the 4 calls were rate limited on qwen3:32b for another 33.8 s, so waiting would not have
  been faster. The text now says most of the fallback's time went to loading qwen3:8b.
- Redactions: the home folder in `results/2026-12-26/ollama-server-full.log` is now `~`.

Dashboard retake (Fig. 2). The first screenshot had two faults: its 5 minute panels still counted the 23:39 bursts,
and its legends were cut off by the panel height, with zero series listed first. The gateway on :8000 was restarted on
the fixed code, qwen3:32b and qwen2.5:1.5b were loaded directly on Ollama with keep_alive 30m (the two load calls
took 16.2 and 1.8 s, `results/article-bench/dashboard-retake-ollama.txt`), and nothing called Ollama from 01:06:03 to
01:11:34 (331 s). Then `scripts/smoke.py --n 8 --deadline-ms 20000 --max-tokens 128` at 01:11:34 and the same with
`--n 16` 36 s later, as in the 23:43:56 pair. The commands are in `probes/dashboard_bursts.sh`.

| start | loaded at start | exclusive group | n | answered | 504 | 429 |
|---|---|---|---|---|---|---|
| 01:11:34 (cold-sample fix in) | 32b + 1.5b | yes | 8 | 8 (4 by 32b, 4 by 1.5b) | 0 | 0 |
| same, 36 s later | | yes | 16 | 8 (4 and 4) | 0 | 8 |

The same result as the 23:43:56 pair: qwen3:32b and qwen2.5:1.5b each held at the in-flight cap of 4, qwen3:8b refused
because it would have waited about 21 s for qwen3:32b to unload, and the 8 that found both caps full refused at once.
The qwen3:32b answers were 34 to 39 tokens and finished 4.7 to 16.1 s after arrival, one after another. The 24 call
log lines are appended to `results/article-bench/dashboard-bursts.jsonl` (now 120 lines). The legends of the
provisioned dashboard are now sorted by their maximum (`ops/grafana/dashboards/gateway.json`), and each of the five
panels was captured on its own in Grafana's panel view, so every series that was not zero shows. The first captures
(700 and 900 px wide) printed their text at about 3.5 pt, so the panels were captured again 420, 300 and 570 px wide
and 560 px tall (less height would hide some of the five legend rows), with the time range 01:11:20 to 01:13:06 so the
01:13:00 label is not cut; the figure text now prints at about 6 pt. The screenshots are in
`results/article-bench/dashboard-panels/`; `article/dashboard_figure.py` brings them to one scale and puts them
together. The calls-in-flight panel was left out of the figure: Grafana plots it one point every 15 s (its default
query step; Prometheus itself scrapes every 5 s, `ops/prometheus.yml`), and those points show at most 3 calls in
flight on qwen3:32b, never the 4 the call log shows (screenshot kept as
`results/article-bench/dashboard-panels/panel-11-700x560.jpg`).

## 2026-12-27, later: final review round

A last review of the write-up, code, README and notes (numbers, code, text, figures and layout, notes), each
reviewer's findings checked by a second reader, confirmed 37 problems and refuted none outright. Code fixes; 282 tests
pass, and each new test fails with its fix reverted in a scratch copy.
- Cold loads, again. The rule above missed a real reload. A call is admitted while its model is listed as loaded,
  but a model of its exclusive group can unload that model before Ollama runs the call (for example a qwen3:32b call
  admitted while a qwen3:8b fallback waits in Ollama's queue for qwen3:32b's calls). The call then pays a full load
  while its attempt says resident, and the load went uncounted. Loads reported by a model that was already loaded
  are at most 1.48 s in the call logs under `results/`. So a reported `load_duration` over 1 s (`COLD_LOAD_S`) now
  feeds the cold average and `gatewise_cold_loads_total` when the call found the model unloaded or could not tell
  (/api/ps did not answer), or when it is over 5 s (`RELOAD_S`) even if the model was listed as loaded. Any reported
  load over 1 s also clears the cached loaded-models list (`forget_resident`), because that load may have unloaded
  another model of the group. One of the four 23:31:32 samples (`results/article-bench/dashboard-cold-bursts.jsonl`
  line 15, 1.02 s) was on a call that found qwen3:32b listed as not loaded, because the stale-list bug of 23:30 was
  still in the code, so both rules would still take it, although Ollama's log shows no load then; the other three
  are now skipped. Tests: `test_a_reload_after_admission_still_counts` and
  `test_any_load_over_1_s_clears_the_cached_loaded_list`.
- A `forget_resident` that came while another thread was fetching /api/ps was lost: the fetch then marked its answer,
  which could predate the load, as fresh for 2 s. A generation counter now tells the fetch that a forget happened
  while it ran, so the next call asks Ollama again. Test:
  `test_a_forget_during_a_fetch_of_the_loaded_list_is_not_lost`.
- New test `test_a_failed_refresh_keeps_the_last_model_list`: when Ollama stops answering, `/healthz` sees it down,
  while `/v1/models` and the model lookup keep the last list of pulled models.

Notes corrected in the same round:
- Wording of the 16:00 fallback, again: the bullet above ("most of the fallback's time went to loading qwen3:8b") was
  still wrong. Ollama's log (`results/2026-12-26/ollama-server-full.log` lines 3005, 3108, 3114 and 3324) and the call
  log (`calls-first-live-bursts.jsonl` rows 28 to 32) show that about 26.6 s went to waiting for qwen3:32b's calls (one
  running, three waiting) to finish so Ollama could unload it, and about 2.8 s to the qwen3:8b load. The 16:00 entry
  and D10 now say so.
- Raw files for numbers that had none: `results/2026-12-26/live-rebuilt-calls.jsonl` (the 21:14 entry),
  `results/article-bench/ollama-cache-state.txt` (the prompt cache line) and
  `results/article-bench/dashboard-retake-ollama.txt` (the loads before the retake). In that last file the two load
  calls took 16.2 s (qwen3:32b) and 1.8 s (qwen2.5:1.5b), and nothing called Ollama from 01:06:03 to 01:11:34
  (331 s); the retake paragraph now gives those numbers, and the commands, with keep_alive 30m, are in
  `probes/dashboard_bursts.sh`.
- D12 described the breaker rule more broadly than the code (`upstream.classify_error`, `Router._failed`): Ollama's
  503, a prompt that is too long, a missing feature and a 404 fall back without a count, other request errors go
  back to the client, and a timeout counts only when nothing was queued ahead of it and the model was not known to be
  unloaded. D12 now says so; D5, D10 and D19 now give the body-size limit and the cold-load rule of this round.

## 2026-12-27, later: dashboard figures split

The five-panel dashboard figure was a collage, its stat panel (share of requests that fell back, 50%) carried no
information the other panels did not, and its text printed at about 6 pt. It is now two figures, each one panel
captured on its own: requests per second by the model that answered, and fallbacks per second by origin,
destination and reason (`results/article-bench/dashboard-panels/panel-1-720x440.jpg` and `panel-4-720x440.jpg`,
720 css px wide, auto-refresh off, same time range 01:11:20 to 01:13:06). At the full text width their text prints at
about 9 pt. The rate panels of the provisioned dashboard (`ops/grafana/dashboards/gateway.json`, panels 1, 3, 4, 5, 8
and 11) now hide a series whose maximum over the time range is 0, so a legend lists only what happened. In the
fallbacks panel the two series have the same values (16 fallbacks each over the two bursts), so one line lies on top
of the other. `article/dashboard_figure.py` now only crops each capture to its panel.
