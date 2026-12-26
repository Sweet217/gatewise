"""One JSON line per request: what the paper's analysis reads (metrics are for dashboards, this is the raw record)."""

from __future__ import annotations

import json
import os
import threading


class CallLog:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def write(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
