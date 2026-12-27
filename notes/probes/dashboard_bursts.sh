#!/bin/zsh
# The bursts behind Fig. 2 of the write-up (run 2026-12-27 at 01:06 against the gateway on :8000, exclusive group set):
# load qwen3:32b and qwen2.5:1.5b directly on Ollama with keep_alive 30m, so they stay loaded through the quiet
# period, send nothing for QUIET seconds so the 5 minute windows start empty, then a burst of 8 and, 20 s after it
# ends, a burst of 16, both with a 20 s deadline. Output: notes/results/article-bench/dashboard-bursts.jsonl, last 24
# lines (copied from the gitignored logs/calls.jsonl).
cd "$(dirname "$0")/../.." || exit 1  # the repository root
QUIET=${QUIET:-330}
for m in qwen3:32b qwen2.5:1.5b; do
  curl -s localhost:11434/api/chat -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":false,\"think\":false,\"keep_alive\":\"30m\",\"options\":{\"num_ctx\":4096,\"num_predict\":1}}" \
    | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('model'), 'load', round(d.get('load_duration',0)/1e9,1), 's')"
done
curl -s localhost:11434/api/ps | python3 -c "import json,sys; print('loaded:', [m['name'] for m in json.load(sys.stdin)['models']])"
echo "quiet for $QUIET s from $(date +%H:%M:%S) (no gateway traffic, so the 5 minute windows start empty)"
sleep $QUIET
echo "burst of 8 at $(date +%H:%M:%S)"
uv run python scripts/smoke.py --n 8 --deadline-ms 20000 --max-tokens 128 2>&1 | python3 -c "
import sys,json,collections; r=[json.loads(l) for l in sys.stdin if l.startswith('{')]; print(collections.Counter((x['status'],x.get('served')) for x in r))"
sleep 20
echo "burst of 16 at $(date +%H:%M:%S)"
uv run python scripts/smoke.py --n 16 --deadline-ms 20000 --max-tokens 128 2>&1 | python3 -c "
import sys,json,collections; r=[json.loads(l) for l in sys.stdin if l.startswith('{')]; print(collections.Counter((x['status'],x.get('served')) for x in r))"
echo "done at $(date +%H:%M:%S)"
curl -s localhost:11434/api/ps | python3 -c "import json,sys; print('loaded:', [m['name'] for m in json.load(sys.stdin)['models']])"
