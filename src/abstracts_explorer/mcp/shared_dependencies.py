"""
Shared, patchable dependencies for MCP tools.

Tool modules access these through ``shared_dependencies.X`` so tests can patch a single
module instead of every tool module.

Dependencies are resolved lazily on first attribute access so importing
``abstracts_explorer.mcp`` does not pull in embeddings, ChromaDB, or OpenAI.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from abstracts_explorer.clustering import ClusteringManager
    from abstracts_explorer.db import DatabaseManager
    from abstracts_explorer.embeddings import EmbeddingsManager

__all__ = [
    "ClusteringManager",
    "DatabaseManager",
    "EmbeddingsManager",
    "get_config",  # noqa: F822
    "_recommend_related_papers",  # noqa: F822
    "_suggest_authors_to_meet",  # noqa: F822
    "_summarize_interesting_papers",  # noqa: F822
]

_LAZY_ATTRIBUTES = {
    "ClusteringManager": ("abstracts_explorer.clustering", "ClusteringManager"),
    "DatabaseManager": ("abstracts_explorer.db", "DatabaseManager"),
    "EmbeddingsManager": ("abstracts_explorer.embeddings", "EmbeddingsManager"),
    "get_config": ("abstracts_explorer.config", "get_config"),
    "_recommend_related_papers": (
        "abstracts_explorer.interesting_papers",
        "recommend_related_papers",
    ),
    "_suggest_authors_to_meet": (
        "abstracts_explorer.interesting_papers",
        "suggest_authors_to_meet",
    ),
    "_summarize_interesting_papers": (
        "abstracts_explorer.interesting_papers",
        "summarize_interesting_papers",
    ),
}


def __getattr__(name: str) -> Any:
    """
    Resolve a shared dependency lazily on first access.

    Parameters
    ----------
    name : str
        Attribute requested from this module.

    Returns
    -------
    Any
        The resolved dependency, cached on the module for subsequent accesses.

    Raises
    ------
    AttributeError
        If *name* is not a known shared dependency.
    """
    try:
        module_name, attribute = _LAZY_ATTRIBUTES[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """
    List the module's attributes, including unresolved lazy dependencies.

    Returns
    -------
    list of str
        Sorted attribute names.
    """
    return sorted({*globals(), *_LAZY_ATTRIBUTES})
