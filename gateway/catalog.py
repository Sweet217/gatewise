"""What Ollama has: which models are pulled, which are loaded, and what each one can do. Cached in the process,
because the router asks on every call and Ollama's answers change rarely.

The pulled-models list also guards cardinality: a model outside the chain is served only if Ollama lists it, so a
client sending random names cannot create Redis keys or Prometheus series for each one.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

TAGS_FRESH_S = 30.0  # how long the pulled-models list is trusted
TAGS_RETRY_S = 5.0  # an unknown name refreshes the list at most this often, so junk names cannot flood Ollama
PS_FRESH_S = 2.0  # how long the loaded-models list is trusted


class ModelListUnavailable(Exception):
    """Ollama could not be asked for its models and nothing is cached."""


class Catalog:
    def __init__(self, upstream, clock_s: Callable[[], float] = time.monotonic):
        self.upstream = upstream
        self.clock_s = clock_s
        self._lock = threading.Lock()
        self._tags: list[str] | None = None
        self._tags_at = float("-inf")
        self._tags_tried_at = float("-inf")
        self._ps: set[str] | None = None
        self._ps_at = float("-inf")
        self._caps: dict[str, frozenset[str]] = {}

    # Pulled models -------------------------------------------------------------------------------------------------

    def _refresh_tags(self, timeout_s: float = 1.5) -> list[str] | None:
        with self._lock:
            self._tags_tried_at = self.clock_s()  # claimed before the call, so threads do not all ask at once
        tags = self.upstream.tags(timeout_s=timeout_s)
        with self._lock:
            if tags is not None:
                self._tags, self._tags_at = tags, self.clock_s()
            return self._tags

    def tags(self, *, fresh: bool = False, timeout_s: float = 1.5) -> list[str] | None:
        """The pulled models, from the cache when it is recent. None when Ollama was never reachable."""
        if fresh or self.clock_s() - self._tags_at > TAGS_FRESH_S:
            if fresh or self.clock_s() - self._tags_tried_at > TAGS_RETRY_S:
                return self._refresh_tags(timeout_s)
        return self._tags

    def resolve(self, name: str) -> str | None:
        """The name Ollama lists for `name` (a name with no tag means ":latest"), or None when it is not pulled.
        Raises ModelListUnavailable when there is no list to check against."""
        def find(tags):
            for candidate in (name, f"{name}:latest"):
                if candidate in tags:
                    return candidate
            return None

        tags = self.tags()
        if tags is not None and (hit := find(tags)):
            return hit
        if self.clock_s() - self._tags_tried_at > TAGS_RETRY_S:  # a miss may be a model pulled a moment ago
            tags = self._refresh_tags()
        if tags is None:
            raise ModelListUnavailable("cannot reach Ollama to check the model list")
        return find(tags)

    # Loaded models -------------------------------------------------------------------------------------------------

    def resident(self, model: str) -> bool | None:
        """True when the model is loaded, False when it is not, None when Ollama cannot say."""
        with self._lock:
            stale = self.clock_s() - self._ps_at > PS_FRESH_S
            if stale:
                self._ps_at = self.clock_s()  # claimed before the call, so threads do not all ask at once
        if stale:
            names = self.upstream.ps(timeout_s=0.5)
            with self._lock:
                self._ps = set(names) if names is not None else None
        if self._ps is None:
            return None
        return model in self._ps or f"{model}:latest" in self._ps

    def forget_resident(self) -> None:
        """A call just loaded or swapped models: ask again next time."""
        self._ps_at = float("-inf")

    # Capabilities --------------------------------------------------------------------------------------------------

    def can_think(self, model: str) -> bool | None:
        """Whether the model can think, from /api/show, asked once per model. None (not cached) when Ollama could
        not say, so the next call asks again."""
        caps = self._caps.get(model)
        if caps is None:
            got = self.upstream.show(model, timeout_s=2.0)
            if got is None:
                return None
            caps = self._caps[model] = frozenset(got)
        return "thinking" in caps

    def mark_cannot_think(self, model: str) -> None:
        """Ollama refused think for this model: remember it, so the next call does not send it."""
        self._caps[model] = self._caps.get(model, frozenset({"completion"})) - {"thinking"}
