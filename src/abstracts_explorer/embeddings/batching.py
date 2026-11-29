"""
Batch iteration helpers.
"""

from collections.abc import Iterator, Sequence
from typing import Any


def iter_batches(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    """Yield consecutive slices of *items* with at most *size* elements."""
    for start in range(0, len(items), size):
        yield items[start : start + size]
