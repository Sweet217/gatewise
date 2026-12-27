# notes

The working record of gatewise, kept for the paper. Every test result and every decision goes here, with the date,
the raw output, and the reason.

- `engineering-log.md`: what was done, in order. What broke, how it was found, what fixed it, and the numbers.
- `decisions.md`: each design decision on its own: the problem, the choice, why, what else was considered, and the
  evidence.
- `results/<date>/`: raw outputs exactly as produced (call logs, server log excerpts, probe and test output). Never
  edited after the fact. A summary in the log points to the file it came from.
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
6. Ollama behaviour: `uv run python notes/probes/ollama_behaviour.py`,
   `uv run python notes/probes/ollama_queue_cancel_truncate.py` and
   `uv run python notes/probes/ollama_truncate_think_roles.py` (small models only).
