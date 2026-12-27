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
        self._ps_at = float("-inf")  # when the loaded-models list was fetched
        self._ps_gen = 0  # counts forget_resident() calls, so a fetch can tell that one happened while it ran
        self._ps_fetch = threading.Lock()  # one fetch at a time; callers that need fresh data wait for it
        self._caps: dict[str, frozenset[str]] = {}

    # Pulled models -------------------------------------------------------------------------------------------------

    def _refresh_tags(self, timeout_s: float = 1.5) -> list[str] | None:
        """Ask Ollama now. Returns its list, or None when it did not answer; the cache keeps the last good list."""
        with self._lock:
            self._tags_tried_at = self.clock_s()  # claimed before the call, so threads do not all ask at once
        tags = self.upstream.tags(timeout_s=timeout_s)
        if tags is not None:
            with self._lock:
                self._tags, self._tags_at = tags, self.clock_s()
        return tags

    def tags(self, *, fresh: bool = False, timeout_s: float = 1.5) -> list[str] | None:
        """The pulled models, from the cache when it is recent. None when Ollama was never reachable.

        fresh=True asks Ollama now and answers only from that: None means Ollama did not answer this time, even
        when an older list is cached. /healthz uses it, so a down Ollama fails the check."""
        if fresh:
            return self._refresh_tags(timeout_s)
        if self.clock_s() - self._tags_at > TAGS_FRESH_S and self.clock_s() - self._tags_tried_at > TAGS_RETRY_S:
            self._refresh_tags(timeout_s)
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
            self._refresh_tags()
            tags = self._tags  # the new list, or the cached one when Ollama did not answer
        if tags is None:
            raise ModelListUnavailable("cannot reach Ollama to check the model list")
        return find(tags)

    # Loaded models -------------------------------------------------------------------------------------------------

    def resident(self, model: str) -> bool | None:
        """True when the model is loaded, False when it is not, None when Ollama cannot say.

        A stale list is never answered from. The first caller fetches; callers that arrive during the fetch wait
        for it (at most the 0.5 s timeout) instead of reading the old list. After a long idle spell the old list can
        be hours old: a burst then sent four calls to a model it listed as loaded, which had been unloaded since."""
        if self.clock_s() - self._ps_at > PS_FRESH_S:
            with self._ps_fetch:
                if self.clock_s() - self._ps_at > PS_FRESH_S:  # nobody refreshed it while this caller waited
                    gen = self._ps_gen
                    names = self.upstream.ps(timeout_s=0.5)
                    with self._lock:
                        self._ps = set(names) if names is not None else None
                        # A forget during the fetch means this answer may predate the load: ask again next time.
                        self._ps_at = self.clock_s() if self._ps_gen == gen else float("-inf")
        ps = self._ps
        if ps is None:
            return None
        return model in ps or f"{model}:latest" in ps

    def forget_resident(self) -> None:
        """A call just loaded or swapped models: ask again next time."""
        with self._lock:
            self._ps_gen += 1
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
