"""Lightweight thread-safe in-memory HTTP response TTL cache for ReiShI API."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

DEFAULT_MAX_ENTRIES = 128
DEFAULT_TTL_SEC = 15.0
DEFAULT_MAX_ENTRY_BYTES = 4 * 1024 * 1024  # 4 MiB

_NEVER_CACHE_PREFIXES: tuple[str, ...] = (
    "/api/sealed-audit",
    "/api/events/stream",
    "/api/export/dataset",
    "/api/relay",
)

_HEAVY_VIEW_PREFIXES: tuple[str, ...] = ("/api/views/",)
_HEAVY_VIEW_EXACT: frozenset[str] = frozenset({"/api/integrity/report"})

_READONLY_POST_PATHS: frozenset[str] = frozenset(
    {
        "/api/experiments/prior-art",
        "/api/incidents/match-symptoms",
    }
)


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """Immutable cached HTTP response payload with TTL metadata."""

    body: bytes
    media_type: str
    status_code: int
    stored_at: float
    ttl_sec: float


class ResponseTtlCache:
    """Thread-safe bounded LRU-style TTL cache for serialized HTTP responses."""

    def __init__(
        self,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        default_ttl_sec: float = DEFAULT_TTL_SEC,
        max_entry_bytes: int = DEFAULT_MAX_ENTRY_BYTES,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1.")
        if default_ttl_sec < 0.0:
            raise ValueError("default_ttl_sec must be >= 0.")
        if max_entry_bytes < 0:
            raise ValueError("max_entry_bytes must be >= 0.")
        self._max_entries = max_entries
        self._default_ttl_sec = float(default_ttl_sec)
        self._max_entry_bytes = max_entry_bytes
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._invalidations = 0

    def get(self, key: str) -> tuple[CacheEntry, float] | None:
        """Return `(entry, age_sec)` if present and unexpired, else `None`."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            age_sec = max(0.0, self._clock() - entry.stored_at)
            if age_sec >= entry.ttl_sec:
                self._entries.pop(key, None)
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return entry, age_sec

    def set(
        self,
        key: str,
        *,
        body: bytes,
        media_type: str,
        status_code: int = 200,
        ttl_sec: float | None = None,
    ) -> None:
        """Store an entry if within TTL and max-size bounds, evicting LRU entries."""
        effective_ttl = self._default_ttl_sec if ttl_sec is None else float(ttl_sec)
        if effective_ttl <= 0.0 or len(body) > self._max_entry_bytes:
            return
        with self._lock:
            entry = CacheEntry(
                body=body,
                media_type=media_type,
                status_code=status_code,
                stored_at=self._clock(),
                ttl_sec=effective_ttl,
            )
            self._entries[key] = entry
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def invalidate_all(self) -> int:
        """Clear all entries, increment invalidations counter, and return cleared count."""
        with self._lock:
            cleared = len(self._entries)
            self._entries.clear()
            self._invalidations += 1
            return cleared

    def stats(self) -> dict[str, int]:
        """Return a snapshot of current cache size and hit/miss/invalidation counts."""
        with self._lock:
            return {
                "entries": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "invalidations": self._invalidations,
            }


def resolve_cache_ttl(path: str, *, base_ttl_sec: float = DEFAULT_TTL_SEC) -> float | None:
    """Resolve the cache TTL for a GET path, or `None` when the route must never be cached."""
    if base_ttl_sec <= 0.0 or not path.startswith("/api/"):
        return None
    normalized = path.rstrip("/")
    for prefix in _NEVER_CACHE_PREFIXES:
        if normalized == prefix or normalized.startswith(f"{prefix}/"):
            return None
    if normalized in _HEAVY_VIEW_EXACT or any(
        normalized.startswith(prefix) for prefix in _HEAVY_VIEW_PREFIXES
    ):
        return max(float(base_ttl_sec) * 2.0, 30.0)
    return float(base_ttl_sec)


def is_readonly_post(path: str) -> bool:
    """Return `True` only for read-only POST endpoints that do not mutate backend state."""
    return path.rstrip("/") in _READONLY_POST_PATHS


__all__ = [
    "DEFAULT_MAX_ENTRIES",
    "DEFAULT_MAX_ENTRY_BYTES",
    "DEFAULT_TTL_SEC",
    "CacheEntry",
    "ResponseTtlCache",
    "is_readonly_post",
    "resolve_cache_ttl",
]
