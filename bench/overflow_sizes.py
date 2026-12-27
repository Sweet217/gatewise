"""Characters and the guard's estimate for each overflow prompt (the prompts are rebuilt from their seeds)."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import OUT, overflow_prompts  # noqa: E402
from gateway.router import guard_tokens  # noqa: E402

rows = [{"records": p["records"], "seed": p["seed"], "chars": sum(len(m["content"]) for m in p["messages"]),
         "estimate": guard_tokens(p["messages"], 3.0)} for p in overflow_prompts()]
with open(os.path.join(OUT, "overflow_sizes.json"), "w") as f:
    json.dump({"guard_chars_per_token": 3.0, "rows": rows}, f, indent=1)
print(len(rows), "rows")
