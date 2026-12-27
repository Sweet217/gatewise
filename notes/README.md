# notes

The working record of gatewise, kept for the paper. Every test result and every decision goes here, with the date,
the raw output, and the reason.

- `engineering-log.md`: what was done, in order. What broke, how it was found, what fixed it, and the numbers.
- `decisions.md`: each design decision on its own: the problem, the choice, why, what else was considered, and the
  evidence.
- `results/<date>/`: raw outputs exactly as produced (call logs, server log excerpts, probe and test output). Never
  edited after the fact, except for these: in some files the local repository path is shown as `<repo>` and the
  home folder as `~`; `2026-12-26/hardening-review.json` had British spellings made American and its wording
  changed in about a dozen places; and on 2026-12-27 the author's annotation lines (header and summary) of
  `2026-12-26/ollama-probes.txt` and `ollama-probes-truncate-think-roles.txt` had two British spellings made
  American, with the probe's file name changed to match (`ollama_behavior.py`). A summary in the log points to the
  file it came from.
- `results/article-bench/`: the write-up's raw data: one JSON file per `bench/bench.py` experiment, plus
  `overflow_sizes.json` from `bench/overflow_sizes.py`; each benchmark gateway's call log in `calllogs/`; run 1's
  overhead and burst results in `run1-lookahead0/`; the console logs `run.log`, `run2.log` and `run3.log`, with the
  repository path shown as `<repo>`; lines copied from the call log of the gateway on :8000 (`listing-call.json`,
  `dashboard-bursts.jsonl`, `dashboard-cold-bursts.jsonl`) and from Ollama's log (`ollama-truncation-warnings.log`,
  `dashboard-cold-bursts-ollama.txt`, `dashboard-retake-ollama.txt`, `ollama-cache-state.txt`, home folder shown as
  `~`); and the panel screenshots in `dashboard-panels/`. `dashboard-bursts.jsonl` was appended to once, on
  2026-12-27, with the 24 lines of the dashboard retake (see the engineering log).
- `probes/`: the small scripts that produced the probe results, so every number can be re-run.

Rules for this folder:
- Record failures as carefully as successes. Most of what the gateway does exists because something failed first.
- A number without its raw file is not a result yet.
- Only this project's own runs and public sources. Every number comes from a file in `results/` or a cited paper.

## Where to start (reproduce from zero)

1. Models: `ollama pull qwen3:32b`, `ollama pull qwen3:8b`, `ollama pull qwen2.5:1.5b` (about 20, 5 and 1 GB).
2. Services: `docker compose -f ops/docker-compose.yml up -d` (Redis, Prometheus, Grafana on 127.0.0.1).
3. Tests: `uv run pytest -q` (starts its own redis-server; no Ollama needed).
4. Gateway: `uv run python -m gateway` (port 8000). Dashboard at http://localhost:3000.
5. Load: `uv run python scripts/smoke.py` for a burst of parallel calls.
6. Ollama behavior: `uv run python notes/probes/ollama_behavior.py`,
   `uv run python notes/probes/ollama_queue_cancel_truncate.py` and
   `uv run python notes/probes/ollama_truncate_think_roles.py` (small models only).
