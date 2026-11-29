"""
Thread-safe TTL cache for database and ORCID metadata queries.

The cache is process-local; separate processes do not share entries.
"""

from __future__ import annotations

import time
from typing import Callable

from abstracts_explorer.cache import TtlLruCache


class MetadataCache(TtlLruCache):
    """
    Thread-safe, time-to-live cache for metadata query results.

    This is a thin configuration of :class:`TtlLruCache` that retains the
    explicit ``ttl_seconds`` argument used by metadata callers.

    Parameters
    ----------
    clock : callable, optional
        Monotonic clock used for expiry checks. Defaults to
        :func:`time.monotonic`.
    max_entries : int, optional
        Maximum number of cached entries, by default 1000.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic, max_entries: int = 1000) -> None:
        super().__init__(max_entries=max_entries, clock=clock)

    def invalidate_database(self, database_url: str) -> None:
        """Remove all entries whose key starts with *database_url*."""
        self.invalidate_prefix((database_url,))


__all__ = [
    "MetadataCache",
]
