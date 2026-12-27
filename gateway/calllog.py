"""One JSON line per request: what the paper's analysis reads (metrics are for dashboards, this is the raw record).

A write that fails (full disk, a lone surrogate in a logged prompt, a value JSON cannot hold) is counted and
skipped: losing a log line is better than turning an answer the model already gave into a 500.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Callable


class CallLog:
    def __init__(self, path: str, on_error: Callable[[], None] | None = None):
        self.path = path
        self.on_error = on_error
        self._lock = threading.Lock()
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def write(self, record: dict) -> bool:
        try:
            # allow_nan False: a bare NaN would make the line unreadable for strict JSON readers.
            line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            # backslashreplace writes a lone surrogate as the JSON escape \ud83d, so the line stays valid JSON.
            with self._lock, open(self.path, "a", encoding="utf-8", errors="backslashreplace") as f:
                f.write(line + "\n")
            return True
        except (OSError, ValueError, TypeError):
            if self.on_error:
                self.on_error()
            return False
